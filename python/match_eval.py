import argparse
import concurrent.futures
import math
import queue
import random
from pathlib import Path

import chess
import chess.engine

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_AILEN = ROOT_DIR / "target" / "release" / "ailen.exe"
DEFAULT_SF = Path(r"C:\gitt\chess-analyzer\engines\stockfish.exe")


def generate_openings(num_pairs: int, plies: int = 6, seed: int = 42) -> list[chess.Board]:
    rng = random.Random(seed)
    openings: list[chess.Board] = []
    attempts = 0
    while len(openings) < num_pairs and attempts < num_pairs * 20:
        attempts += 1
        board = chess.Board()
        ok = True
        for _ in range(plies):
            if board.is_game_over():
                ok = False
                break
            moves = list(board.legal_moves)
            safe = [m for m in moves if not board.is_capture(m) or board.piece_at(m.to_square) is not None]
            board.push(rng.choice(safe if safe else moves))
        if ok and not board.is_game_over():
            openings.append(board)
    return openings


def open_engine(exe: Path, weights: str | None, use_cuda: bool, batch_size: int):
    eng = chess.engine.SimpleEngine.popen_uci(str(exe))
    opts = {}
    if "stockfish" in exe.name.lower():
        opts["Threads"] = 1
        opts["Hash"] = 64
    else:
        opts["UseCUDA"] = use_cuda
        opts["BatchSize"] = batch_size
        opts["UseBook"] = False
        if weights:
            opts["WeightsFile"] = weights
    if opts:
        eng.configure(opts)
    return eng


def worker_loop(
    task_q: queue.Queue,
    result_q: queue.Queue,
    exe1: Path,
    w1: str,
    exe2: Path,
    w2: str | None,
    nodes1: int,
    nodes2: int,
    use_cuda: bool,
    batch_size: int,
):
    eng1 = open_engine(exe1, w1, use_cuda, batch_size)
    eng2 = open_engine(exe2, w2, use_cuda, batch_size)
    try:
        while True:
            try:
                pair_idx, w_is_eng1, fen = task_q.get_nowait()
            except queue.Empty:
                break

            board = chess.Board(fen)
            white_eng = eng1 if w_is_eng1 else eng2
            black_eng = eng2 if w_is_eng1 else eng1
            white_lim = chess.engine.Limit(nodes=nodes1 if w_is_eng1 else nodes2)
            black_lim = chess.engine.Limit(nodes=nodes2 if w_is_eng1 else nodes1)

            while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 120:
                eng = white_eng if board.turn == chess.WHITE else black_eng
                lim = white_lim if board.turn == chess.WHITE else black_lim
                res = eng.play(board, lim)
                if res.move is None:
                    break
                board.push(res.move)

            outcome = board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                sc = 0.5
            else:
                eng1_won = (outcome.winner == chess.WHITE and w_is_eng1) or (
                    outcome.winner == chess.BLACK and not w_is_eng1
                )
                sc = 1.0 if eng1_won else 0.0
            result_q.put((pair_idx, sc))
            task_q.task_done()
    finally:
        eng1.quit()
        eng2.quit()


def score_to_elo_diff(score: float) -> float:
    s = max(0.01, min(0.99, score))
    return -400.0 * math.log10(1.0 / s - 1.0)


def sprt_llr(wins: int, draws: int, losses: int, elo0: float = 0.0, elo1: float = 35.0) -> float:
    n = wins + draws + losses
    if n == 0:
        return 0.0
    score = (wins + 0.5 * draws) / n
    p0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    p1 = 1.0 / (1.0 + 10.0 ** (-elo1 / 400.0))
    s2 = max(1e-6, (wins * (1.0 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * (0.0 - score) ** 2) / n)
    return n * (p1 - p0) * (2.0 * score - p0 - p1) / (2.0 * s2)


def main():
    parser = argparse.ArgumentParser(description="Fast parallel paired-opening chess match runner (persistent engines)")
    parser.add_argument("--exe1", type=str, default=str(DEFAULT_AILEN))
    parser.add_argument("--w1", type=str, required=True, help="Weights for engine 1")
    parser.add_argument("--exe2", type=str, default=str(DEFAULT_AILEN))
    parser.add_argument("--w2", type=str, default=None, help="Weights for engine 2 (optional if Stockfish)")
    parser.add_argument("--pairs", type=int, default=8, help="Number of opening pairs (total games = 2 * pairs)")
    parser.add_argument("--nodes1", type=int, default=1200)
    parser.add_argument("--nodes2", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    exe1 = Path(args.exe1)
    exe2 = Path(args.exe2)
    openings = generate_openings(args.pairs, plies=6, seed=args.seed)

    task_q: queue.Queue = queue.Queue()
    result_q: queue.Queue = queue.Queue()
    total_games = len(openings) * 2
    for i, b in enumerate(openings):
        fen = b.fen()
        task_q.put((i, True, fen))
        task_q.put((i, False, fen))

    wins = draws = losses = 0
    print(
        f"Paired match: {Path(args.w1).name} ({args.nodes1}n) vs "
        f"{Path(args.w2).name if args.w2 else exe2.name} ({args.nodes2}n) | "
        f"{total_games} games, {args.workers} persistent workers",
        flush=True,
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [
            ex.submit(
                worker_loop,
                task_q,
                result_q,
                exe1,
                args.w1,
                exe2,
                args.w2,
                args.nodes1,
                args.nodes2,
                not args.cpu,
                args.batch_size,
            )
            for _ in range(args.workers)
        ]

        for done in range(1, total_games + 1):
            _, sc = result_q.get()
            if sc == 1.0:
                wins += 1
            elif sc == 0.5:
                draws += 1
            else:
                losses += 1
            if done % 2 == 0 or done == total_games:
                pct = 100.0 * (wins + 0.5 * draws) / done
                elo_diff = score_to_elo_diff(pct / 100.0)
                llr = sprt_llr(wins, draws, losses)
                print(
                    f"  [{done:2d}/{total_games}] W/D/L: {wins}/{draws}/{losses} | "
                    f"Score: {pct:5.1f}% | Elo diff: {elo_diff:+5.1f} | LLR(0..35): {llr:+.2f}",
                    flush=True,
                )

        for f in futures:
            f.result()


if __name__ == "__main__":
    main()
