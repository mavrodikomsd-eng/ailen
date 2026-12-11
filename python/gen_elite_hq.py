"""CPU-only generator of strong Stockfish-labelled shards (no torch / CUDA).

Produces two shard folders in the SHARD_DTYPE format (sf_XXXX.bin, raw records):
  data/stockfish_hq3  sharp middlegames (diverse openings -> filtered positions)
  data/endgames_67    6- and 7-piece endgames with varied material balances

Resume: re-run the same command. Complete shards are kept, the unfinished one is
stored in `sf_part.bin` (rewritten atomically every --flush-every positions /
--flush-seconds) and is reloaded on start. --*-count is the TOTAL target per folder.

Example:
  python gen_elite_hq.py --workers 12 --threads 1 --middlegame-count 500000 --endgame-count 300000
"""
import argparse
import math
import os
import random
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import chess
import chess.engine
import numpy as np
from multiprocessing import util as mp_util

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoding import (  # noqa: E402
    MAX_POLICY_TARGETS,
    SHARD_DTYPE,
    cp_to_wdl,
    encode_board_bitboards,
    mate_to_cp,
    move_to_policy_index,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENGINE = r"C:\gitt\chess-analyzer\engines\stockfish.exe"
SOFTMAX_T = 80.0

# --- middlegame selection -------------------------------------------------
MIN_GAP_CP = 35        # top1 - top2 gap that counts as a real choice
MAX_BALANCED_CP = 250  # |eval| that counts as "close to the game value"
MAX_ABS_CP = 800       # drop already decided positions even if the gap is large
MG_FIRST_PLY, MG_LAST_PLY = 12, 44
MG_PER_GAME = 3

# --- endgame material templates: (white non-king pieces, black non-king pieces), weight
# Total non-king pieces is 4 (6-piece) or 5 (7-piece). Colours are swapped randomly.
ENDGAME_TEMPLATES = [
    # rook endings
    ("RP", "RP", 3), ("RPP", "R", 2), ("RPP", "RP", 4), ("RPPP", "R", 2),
    ("RR", "RP", 1), ("RRP", "RR", 1),
    # queen endings
    ("QP", "QP", 2), ("QPP", "Q", 1), ("QPP", "QP", 3), ("QP", "RRP", 1), ("Q", "RRP", 1),
    # bishop / knight
    ("BP", "NP", 2), ("BPP", "BP", 2), ("NPP", "NP", 2), ("BPP", "NP", 2), ("BP", "BP", 2),
    ("NP", "NP", 1), ("BN", "NP", 1), ("BPP", "NPP", 1),
    # imbalances (exchange, minor vs pawns, rook vs minors)
    ("RB", "RN", 2), ("RN", "RB", 1), ("RP", "BNP", 2), ("R", "BBP", 1), ("RB", "RP", 1),
    ("RP", "BP", 2), ("RPP", "BP", 2), ("QP", "RBP", 1),
    # passed-pawn races
    ("PPP", "PP", 3), ("PP", "PP", 2), ("PPP", "PPP", 1), ("BPPP", "PP", 1), ("NPPP", "PP", 1),
]
PIECE_TYPES = {"P": chess.PAWN, "N": chess.KNIGHT, "B": chess.BISHOP,
               "R": chess.ROOK, "Q": chess.QUEEN}


# =========================== worker side ===================================
_cfg = None
_engine = None


def _start_engine():
    global _engine
    eng = chess.engine.SimpleEngine.popen_uci(_cfg["engine"])
    opts = {"Threads": _cfg["threads"], "Hash": _cfg["hash"]}
    if _cfg["syzygy"]:
        opts["SyzygyPath"] = _cfg["syzygy"]
    for k, v in opts.items():
        try:
            eng.configure({k: v})
        except chess.engine.EngineError:
            pass
    try:
        eng.configure({"UCI_ShowWDL": True})
    except chess.engine.EngineError:
        pass
    _engine = eng


def _init_worker(cfg):
    global _cfg
    _cfg = cfg
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # main process handles Ctrl-C
    _start_engine()
    # the engine's background thread is non-daemon: without closing it the worker never exits
    mp_util.Finalize(None, lambda: _engine.close(), exitpriority=10)


def _cp(score, turn):
    pov = score.pov(turn)
    if pov.is_mate():
        return float(mate_to_cp(pov.mate()))
    return float(pov.score())


def _analyse(board, nodes, multipv):
    infos = _engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=multipv)
    out = []
    for info in infos if isinstance(infos, list) else [infos]:
        pv, score = info.get("pv"), info.get("score")
        if pv and score is not None:
            out.append((pv[0], _cp(score, board.turn), info.get("wdl")))
    return out


def _make_record(board, lines):
    """lines: [(move, cp, wdl)] sorted best-first (MultiPV order)."""
    lines = lines[:MAX_POLICY_TARGETS]
    cps = np.array([c for _, c, _ in lines], dtype=np.float64)
    probs = np.exp((cps - cps.max()) / SOFTMAX_T)
    probs /= probs.sum()

    wdl_obj = lines[0][2]
    if wdl_obj is not None:
        w, d, l = wdl_obj.pov(board.turn)
        s = max(1, w + d + l)
        wdl = (w / s, d / s, l / s)
    else:
        wdl = cp_to_wdl(lines[0][1])

    target = {}
    for (mv, _, _), p in zip(lines, probs):
        idx = move_to_policy_index(board, mv)
        target[idx] = target.get(idx, 0.0) + float(p)
    items = sorted(target.items(), key=lambda kv: -kv[1])[:MAX_POLICY_TARGETS]
    tot = sum(p for _, p in items)

    indices = np.zeros(MAX_POLICY_TARGETS, dtype=np.uint16)
    pr = np.zeros(MAX_POLICY_TARGETS, dtype=np.float32)
    for i, (idx, p) in enumerate(items):
        indices[i], pr[i] = idx, p / tot

    bb = encode_board_bitboards(board, is_repetition=board.is_repetition(2))
    return (bb, min(255, board.halfmove_clock), len(items), 0,
            np.array(wdl, dtype=np.float32), indices, pr)


def _sample_move(board, rng, temp):
    lines = _analyse(board, _cfg["play_nodes"], 4)
    if not lines:
        return rng.choice(list(board.legal_moves))
    cps = np.array([c for _, c, _ in lines])
    p = np.exp((cps - cps.max()) / temp)
    p /= p.sum()
    return lines[rng.choices(range(len(lines)), weights=p)[0]][0]


def _middlegame_unit(rng, want):
    recs = []
    while len(recs) < want:
        board = chess.Board()
        record_at = set(rng.sample(range(MG_FIRST_PLY, MG_LAST_PLY), MG_PER_GAME))
        last = max(record_at)
        while board.ply() <= last and not board.is_game_over():
            if board.ply() in record_at and len(board.piece_map()) >= 12:
                lines = _analyse(board, rng.randint(*_cfg["mg_nodes"]), _cfg["multipv"])
                if len(lines) >= 2:
                    gap = lines[0][1] - lines[1][1]
                    ev = lines[0][1]
                    if abs(ev) <= MAX_ABS_CP and (gap >= MIN_GAP_CP or abs(ev) <= MAX_BALANCED_CP):
                        recs.append((board.epd(), _make_record(board, lines)))
            # wide temperature in the opening for diversity, tighter later
            board.push(_sample_move(board, rng, 150.0 if board.ply() < 8 else 60.0))
    return recs


def _random_endgame(rng):
    while True:
        wp, bp, _ = rng.choices(ENDGAME_TEMPLATES, weights=[t[2] for t in ENDGAME_TEMPLATES])[0]
        if rng.random() < 0.5:
            wp, bp = bp, wp
        sqs = rng.sample(range(64), 2 + len(wp) + len(bp))
        board = chess.Board.empty()
        board.set_piece_at(sqs[0], chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(sqs[1], chess.Piece(chess.KING, chess.BLACK))
        ok, k = True, 2
        for color, pieces in ((chess.WHITE, wp), (chess.BLACK, bp)):
            for ch in pieces:
                sq = sqs[k]
                k += 1
                if ch == "P" and chess.square_rank(sq) in (0, 7):
                    ok = False
                    break
                board.set_piece_at(sq, chess.Piece(PIECE_TYPES[ch], color))
            if not ok:
                break
        if not ok:
            continue
        board.turn = rng.random() < 0.5
        if (chess.square_distance(sqs[0], sqs[1]) > 1 and board.is_valid()
                and not board.is_game_over() and not board.is_insufficient_material()):
            return board


def _endgame_unit(rng, want):
    recs = []
    while len(recs) < want:
        board = _random_endgame(rng)
        lines = _analyse(board, _cfg["eg_nodes"], _cfg["multipv"])
        if len(lines) >= 2:
            recs.append((board.epd(), _make_record(board, lines)))
    return recs


def run_unit(task):
    mode, seed, want = task
    rng = random.Random(seed)
    for attempt in range(2):
        try:
            fn = _middlegame_unit if mode == "middlegame" else _endgame_unit
            return fn(rng, want)
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError):
            try:
                _engine.close()
            except Exception:
                pass
            _start_engine()
    return []


# =========================== main side =====================================
class ShardWriter:
    def __init__(self, out_dir, shard_size):
        self.dir, self.size = out_dir, shard_size
        out_dir.mkdir(parents=True, exist_ok=True)
        self.part = out_dir / "sf_part.bin"
        shards = sorted(out_dir.glob("sf_[0-9][0-9][0-9][0-9].bin"))
        self.idx = int(shards[-1].stem[3:]) + 1 if shards else 0
        self.done = sum(p.stat().st_size // SHARD_DTYPE.itemsize for p in shards)
        self.buf = np.zeros(shard_size, dtype=SHARD_DTYPE)
        self.n = 0
        if self.part.exists():
            old = np.fromfile(self.part, dtype=SHARD_DTYPE)[:shard_size]
            self.n = len(old)
            self.buf[: self.n] = old
        self.since_flush = 0
        self.last_flush = time.time()

    @property
    def total(self):
        return self.done + self.n

    def _atomic_write(self, arr, path):
        tmp = path.with_suffix(".tmp")
        arr.tofile(tmp)
        os.replace(tmp, path)

    def add(self, rec):
        self.buf[self.n] = rec
        self.n += 1
        self.since_flush += 1
        if self.n == self.size:
            path = self.dir / f"sf_{self.idx:04d}.bin"
            self._atomic_write(self.buf, path)
            if self.part.exists():
                self.part.unlink()
            print(f"  saved {path.name} ({self.size} positions)", flush=True)
            self.idx += 1
            self.done += self.size
            self.n = 0
            self.since_flush = 0

    def flush(self):
        if self.n:
            self._atomic_write(self.buf[: self.n], self.part)
        self.since_flush = 0
        self.last_flush = time.time()


def run_mode(mode, out_dir, target, args, cfg):
    w = ShardWriter(out_dir, args.shard_size)
    print(f"[{mode}] {out_dir}: have {w.total}/{target}", flush=True)
    if w.total >= target:
        return
    base_seed = args.seed if args.seed is not None else int(time.time())
    unit_id = w.total  # new seeds after a restart
    seen = set()
    t0, start_total, last_log = time.time(), w.total, 0.0
    pool = ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(cfg,))
    pending = set()
    try:
        while w.total < target:
            while len(pending) < args.workers * 2:
                unit_id += 1
                pending.add(pool.submit(run_unit, (mode, f"{base_seed}-{mode}-{unit_id}", args.unit_size)))
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                for epd, rec in f.result():
                    if epd in seen or w.total >= target:
                        continue
                    seen.add(epd)
                    w.add(rec)
            now = time.time()
            if w.since_flush >= args.flush_every or (w.since_flush and now - w.last_flush >= args.flush_seconds):
                w.flush()
            if now - last_log >= 30:
                last_log = now
                rate = (w.total - start_total) / max(now - t0, 1e-9)
                eta = (target - w.total) / rate / 60 if rate else float("inf")
                print(f"[{mode}] {w.total}/{target}  {rate:.1f} pos/s  eta {eta:.0f} min", flush=True)
    except KeyboardInterrupt:
        print(f"[{mode}] interrupted, saving progress...", flush=True)
        raise
    finally:
        for f in pending:
            f.cancel()
        w.flush()
        # Workers can't exit cleanly on their own (python-chess keeps a non-daemon
        # engine thread), so terminate them; unfinished units are simply dropped.
        procs = list(getattr(pool, "_processes", {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(5)
        print(f"[{mode}] saved, total={w.total}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=DEFAULT_ENGINE)
    ap.add_argument("--mode", choices=["both", "middlegame", "endgame"], default="both")
    ap.add_argument("--middlegame-count", type=int, default=200_000, help="total target positions in stockfish_hq3")
    ap.add_argument("--endgame-count", type=int, default=200_000, help="total target positions in endgames_67")
    ap.add_argument("--middlegame-dir", default=str(ROOT / "data" / "stockfish_hq3"))
    ap.add_argument("--endgame-dir", default=str(ROOT / "data" / "endgames_67"))
    ap.add_argument("--workers", type=int, default=None, help="engine processes (default: cpu_count // threads)")
    ap.add_argument("--threads", type=int, default=1, help="Stockfish Threads per worker")
    ap.add_argument("--hash", type=int, default=64, help="Stockfish Hash MB per worker")
    ap.add_argument("--shard-size", type=int, default=50_000)
    ap.add_argument("--multipv", type=int, default=4)
    ap.add_argument("--mg-nodes", type=int, nargs=2, default=[20_000, 25_000], metavar=("MIN", "MAX"))
    ap.add_argument("--eg-nodes", type=int, default=25_000)
    ap.add_argument("--play-nodes", type=int, default=1_000, help="nodes for opening/middlegame move choice")
    ap.add_argument("--syzygy", default=None, help="optional SyzygyPath (exact WDL when tablebases cover the position)")
    ap.add_argument("--unit-size", type=int, default=20, help="positions per worker task")
    ap.add_argument("--flush-every", type=int, default=2_000, help="save partial shard every N positions")
    ap.add_argument("--flush-seconds", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if not Path(args.engine).exists():
        sys.exit(f"Engine not found: {args.engine}")
    args.workers = args.workers or max(1, (os.cpu_count() or 2) // args.threads)
    cfg = {
        "engine": args.engine, "threads": args.threads, "hash": args.hash,
        "syzygy": args.syzygy, "multipv": args.multipv, "mg_nodes": tuple(args.mg_nodes),
        "eg_nodes": args.eg_nodes, "play_nodes": args.play_nodes,
    }
    print(f"workers={args.workers} threads/worker={args.threads} hash={args.hash}MB", flush=True)

    try:
        if args.mode in ("both", "middlegame"):
            run_mode("middlegame", Path(args.middlegame_dir), args.middlegame_count, args, cfg)
        if args.mode in ("both", "endgame"):
            run_mode("endgame", Path(args.endgame_dir), args.endgame_count, args, cfg)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
