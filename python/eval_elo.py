import argparse
import math
import random
from pathlib import Path

import chess
import chess.engine

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_AILEN = ROOT_DIR / "target" / "release" / "ailen.exe"
DEFAULT_SF = Path(r"C:\gitt\chess-analyzer\engines\stockfish.exe")


def random_opening_board(plies: int, rng: random.Random) -> chess.Board:
    board = chess.Board()
    for _ in range(plies):
        if board.is_game_over():
            break
        moves = list(board.legal_moves)
        board.push(rng.choice(moves))
    if board.is_game_over():
        return chess.Board()
    return board


def play_game(
    white_eng: chess.engine.SimpleEngine,
    black_eng: chess.engine.SimpleEngine,
    white_limit: chess.engine.Limit,
    black_limit: chess.engine.Limit,
    start_board: chess.Board,
) -> float:
    """Returns score from White's perspective: 1.0 win, 0.5 draw, 0.0 loss."""
    board = start_board.copy()
    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 120:
        eng = white_eng if board.turn == chess.WHITE else black_eng
        lim = white_limit if board.turn == chess.WHITE else black_limit
        res = eng.play(board, lim)
        if res.move is None:
            break
        board.push(res.move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == chess.WHITE else 0.0


def score_to_elo_diff(score: float) -> float:
    s = max(0.02, min(0.98, score))
    return -400.0 * math.log10(1.0 / s - 1.0)


def evaluate_model_vs_sf(
    ailen_exe: Path,
    sf_exe: Path,
    weights: str | None,
    sf_elo: int,
    games: int,
    ailen_nodes: int,
    sf_time_ms: int,
    seed: int = 42,
):
    ailen = chess.engine.SimpleEngine.popen_uci(str(ailen_exe))
    sf = chess.engine.SimpleEngine.popen_uci(str(sf_exe))
    rng = random.Random(seed)

    try:
        if weights:
            ailen.configure({"WeightsFile": weights, "BatchSize": 32, "OpeningTemp": 0})
        else:
            ailen.configure({"WeightsFile": "<empty>", "BatchSize": 32, "OpeningTemp": 0})

        min_elo = getattr(sf.options.get("UCI_Elo"), "min", 1320)
        max_elo = getattr(sf.options.get("UCI_Elo"), "max", 3190)
        target_elo = max(min_elo, min(max_elo, sf_elo))
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": target_elo, "Threads": 1})

        ailen_limit = chess.engine.Limit(nodes=ailen_nodes)
        sf_limit = chess.engine.Limit(time=sf_time_ms / 1000.0)

        w, d, l = 0, 0, 0
        # Play pairs of games from the same random 4-ply opening with swapped colors
        for g in range(games):
            if g % 2 == 0:
                opening = random_opening_board(4, rng)
                score = play_game(ailen, sf, ailen_limit, sf_limit, opening)
            else:
                # Re-use previous opening with colors swapped
                score_w = play_game(sf, ailen, sf_limit, ailen_limit, opening)
                score = 1.0 - score_w

            if score == 1.0:
                w += 1
            elif score == 0.5:
                d += 1
            else:
                l += 1

        total = max(1, w + d + l)
        pts = (w + 0.5 * d) / total
        est_elo = target_elo + score_to_elo_diff(pts)
        return {
            "weights": weights or "Heuristic",
            "sf_elo": target_elo,
            "w": w,
            "d": d,
            "l": l,
            "score_pct": pts * 100.0,
            "est_elo": est_elo,
        }
    finally:
        ailen.quit()
        sf.quit()


def main():
    parser = argparse.ArgumentParser(description="Estimate Elo of Ailen models against calibrated Stockfish")
    parser.add_argument("--weights", nargs="*", default=None, help="Paths to .onnx models (default: all non-test models in weights/)")
    parser.add_argument("--sf-elo", type=int, default=1500, help="Target Stockfish UCI_Elo")
    parser.add_argument("--games", type=int, default=12, help="Games per model (even number recommended for color balance)")
    parser.add_argument("--nodes", type=int, default=400, help="MCTS nodes per move for Ailen")
    parser.add_argument("--sf-time-ms", type=int, default=50, help="Think time per move for Stockfish in ms")
    args = parser.parse_args()

    if args.weights:
        targets = args.weights
    else:
        wdir = ROOT_DIR / "weights"
        targets = [f"weights/{p.name}" for p in sorted(wdir.glob("*.onnx")) if "test" not in p.name]

    if not targets:
        raise SystemExit("No .onnx models found in weights/")

    print(f"Benchmarking {len(targets)} model(s) vs Stockfish (UCI_Elo={args.sf_elo}, games={args.games}, nodes={args.nodes})", flush=True)
    print("-" * 78, flush=True)
    for w in targets:
        res = evaluate_model_vs_sf(
            DEFAULT_AILEN,
            DEFAULT_SF,
            weights=w,
            sf_elo=args.sf_elo,
            games=args.games,
            ailen_nodes=args.nodes,
            sf_time_ms=args.sf_time_ms,
        )
        print(
            f"{res['weights']:30s} | W/D/L: {res['w']:2d}/{res['d']:2d}/{res['l']:2d} "
            f"| Score: {res['score_pct']:5.1f}% | Est. Elo: ~{res['est_elo']:.0f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
