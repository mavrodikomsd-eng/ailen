import argparse
import io
import json
import math
import time
from pathlib import Path

import chess
import numpy as np
import requests
from urllib3.exceptions import HTTPError as Urllib3HTTPError
import zstandard as zstd

from encoding import (
    MAX_POLICY_TARGETS,
    SHARD_DTYPE,
    cp_to_wdl,
    cp_to_win_prob,
    encode_board_bitboards,
    mate_to_cp,
    move_to_policy_index,
)

LICHESS_EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"


def parse_lichess_record(obj: dict, min_depth: int, temp: float):
    fen = obj.get("fen")
    evals = obj.get("evals")
    if not fen or not evals:
        return None

    # Pick the deepest evaluation available
    best_eval = max(evals, key=lambda e: e.get("depth", 0))
    if best_eval.get("depth", 0) < min_depth:
        return None

    pvs = best_eval.get("pvs")
    if not pvs:
        return None

    board = chess.Board(fen)
    sign = 1.0 if board.turn == chess.WHITE else -1.0

    moves_data = []
    for pv in pvs[:MAX_POLICY_TARGETS]:
        line = pv.get("line", "").strip()
        if not line:
            continue
        first_uci = line.split()[0]
        try:
            mv = chess.Move.from_uci(first_uci)
        except ValueError:
            continue
        if mv not in board.legal_moves:
            continue

        if "mate" in pv:
            cp = mate_to_cp(int(pv["mate"]) * int(sign))
        elif "cp" in pv:
            cp = float(pv["cp"]) * sign
        else:
            continue

        wp = cp_to_win_prob(cp)
        moves_data.append((mv, cp, wp))

    if not moves_data:
        return None

    # Value target comes from the best PV (first line)
    best_cp = moves_data[0][1]
    wdl = cp_to_wdl(best_cp)

    # Soft policy target weighted by win probability with temperature
    wps = np.array([m[2] for m in moves_data], dtype=np.float64)
    scaled = (wps - wps.max()) / max(temp, 1e-4)
    probs = np.exp(scaled)
    probs /= probs.sum()

    indices = np.zeros(MAX_POLICY_TARGETS, dtype=np.uint16)
    prob_arr = np.zeros(MAX_POLICY_TARGETS, dtype=np.float32)
    for i, (mv, _, _) in enumerate(moves_data):
        indices[i] = move_to_policy_index(board, mv)
        prob_arr[i] = float(probs[i])

    bb = encode_board_bitboards(board, is_repetition=False)
    return (
        bb,
        min(255, board.halfmove_clock),
        len(moves_data),
        0,
        np.array(wdl, dtype=np.float32),
        indices,
        prob_arr,
    )


class _ResumableHttpStream(io.RawIOBase):
    """Readable byte stream over HTTP with automatic Range-based reconnects."""

    def __init__(self, url: str, max_retries: int = 20):
        self.url = url
        self.max_retries = max_retries
        self.pos = 0
        self.resp = None
        self.eof = False

    def readable(self) -> bool:
        return True

    def _open(self):
        self._close_resp()
        headers = {"Range": f"bytes={self.pos}-"} if self.pos > 0 else {}
        resp = requests.get(self.url, headers=headers, stream=True, timeout=(15, 60))
        if self.pos > 0 and resp.status_code != 206:
            resp.close()
            raise RuntimeError(f"Expected 206 Partial Content for Range resume, got {resp.status_code}")
        resp.raise_for_status()
        self.resp = resp

    def _close_resp(self):
        if self.resp is not None:
            try:
                self.resp.close()
            except Exception:
                pass
            self.resp = None

    def readinto(self, b) -> int:
        if self.eof:
            return 0
        buf = memoryview(b).cast("B")
        retries = 0
        while True:
            try:
                if self.resp is None:
                    self._open()
                chunk = self.resp.raw.read(len(buf), decode_content=False)
                if not chunk:
                    self.eof = True
                    self._close_resp()
                    return 0
                n = len(chunk)
                buf[:n] = chunk
                self.pos += n
                return n
            except (requests.RequestException, Urllib3HTTPError, OSError) as exc:
                self._close_resp()
                retries += 1
                if retries > self.max_retries:
                    raise
                wait_s = min(15.0, 1.5 * retries)
                print(f"[stream] reconnect #{retries} at byte {self.pos} after {type(exc).__name__}: {exc}", flush=True)
                time.sleep(wait_s)

    def close(self):
        self._close_resp()
        super().close()


def iter_lines(input_path: str | None, url: str):
    dctx = zstd.ZstdDecompressor()
    if input_path:
        with open(input_path, "rb") as f:
            with dctx.stream_reader(f) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    yield line
    else:
        with _ResumableHttpStream(url) as raw_stream:
            with dctx.stream_reader(raw_stream) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    yield line


def main():
    parser = argparse.ArgumentParser(description="Prepare Ailen binary shards from Lichess eval DB")
    parser.add_argument("--input", type=str, default=None, help="Local .jsonl.zst path (streams from Lichess if omitted)")
    parser.add_argument("--url", type=str, default=LICHESS_EVAL_URL)
    parser.add_argument("--out-dir", type=str, default="data/lichess")
    parser.add_argument("--max-positions", type=int, default=500_000)
    parser.add_argument("--shard-size", type=int, default=250_000)
    parser.add_argument("--min-depth", type=int, default=12)
    parser.add_argument("--temp", type=float, default=0.03)
    parser.add_argument("--skip", type=int, default=0, help="Skip first N valid positions (to resume/extend existing shards)")
    parser.add_argument("--start-shard", type=int, default=0, help="Starting shard file index")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    buf = np.zeros(args.shard_size, dtype=SHARD_DTYPE)
    buf_idx = 0
    shard_idx = args.start_shard
    total = 0
    skipped = 0

    for raw_line in iter_lines(args.input, args.url):
        if total >= args.max_positions:
            break
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError:
            continue

        rec = parse_lichess_record(obj, min_depth=args.min_depth, temp=args.temp)
        if rec is None:
            continue

        if skipped < args.skip:
            skipped += 1
            if skipped % 200_000 == 0:
                print(f"Skipped {skipped}/{args.skip} existing positions...", flush=True)
            continue

        buf[buf_idx] = rec
        buf_idx += 1
        total += 1

        if buf_idx == args.shard_size:
            shard_path = out_dir / f"lichess_{shard_idx:04d}.bin"
            buf.tofile(shard_path)
            print(f"Saved {shard_path} ({buf_idx} positions, total={total})")
            shard_idx += 1
            buf_idx = 0

        if total % 50_000 == 0:
            print(f"Processed {total}/{args.max_positions} positions...")

    if buf_idx > 0:
        shard_path = out_dir / f"lichess_{shard_idx:04d}.bin"
        buf[:buf_idx].tofile(shard_path)
        print(f"Saved {shard_path} ({buf_idx} positions, total={total})")


if __name__ == "__main__":
    main()
