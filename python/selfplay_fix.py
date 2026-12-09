import argparse
from pathlib import Path
import chess
import chess.engine
import chess.pgn
import numpy as np

from encoding import SHARD_DTYPE
from gen_stockfish import analyse_position

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_AILEN = ROOT_DIR / "target" / "release" / "ailen.exe"
DEFAULT_SF = Path(r"C:\gitt\chess-analyzer\engines\stockfish.exe")


def play_selfplay_games(
    ailen_exe: Path,
    weights: str,
    games: int,
    nodes: int,
    batch_size: int,
    opening_temp: int,
    pgn_out: Path,
):
    pgn_out.parent.mkdir(parents=True, exist_ok=True)
    if pgn_out.exists():
        pgn_out.unlink()
    weights_path = str((ROOT_DIR / weights).resolve()) if not Path(weights).is_absolute() else weights
    eng = chess.engine.SimpleEngine.popen_uci(str(ailen_exe), cwd=str(ROOT_DIR))
    eng.configure({
        "WeightsFile": weights_path,
        "BatchSize": batch_size,
        "OpeningTemp": opening_temp,
        "UseBook": False,
    })

    played_boards: list[tuple[chess.Board, chess.Move]] = []

    try:
        for g in range(1, games + 1):
            board = chess.Board()
            game = chess.pgn.Game()
            game.headers["Event"] = "Ailen Self-Play"
            game.headers["White"] = Path(weights).name
            game.headers["Black"] = Path(weights).name
            node = game

            while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 120:
                res = eng.play(board, chess.engine.Limit(nodes=nodes))
                if res.move is None:
                    break
                played_boards.append((board.copy(), res.move))
                board.push(res.move)
                node = node.add_variation(res.move)

            outcome = board.outcome(claim_draw=True)
            game.headers["Result"] = outcome.result() if outcome else "1/2-1/2"
            with open(pgn_out, "a", encoding="utf-8") as f:
                print(game, file=f, end="\n\n")
            print(f"Played game {g}/{games}: {len(board.move_stack)} plies -> {game.headers['Result']}", flush=True)
    finally:
        eng.quit()

    return played_boards


def annotate_mistakes_with_stockfish(
    positions: list[tuple[chess.Board, chess.Move]],
    sf_exe: Path,
    out_dir: Path,
    sf_nodes: int,
    mistake_cp: int,
    threads: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = chess.engine.SimpleEngine.popen_uci(str(sf_exe))
    try:
        sf.configure({"Threads": threads, "UCI_ShowWDL": True})
    except chess.engine.EngineError:
        pass

    records = []
    prev_cp_white = 0.0
    mistakes_found = 0

    try:
        for i, (board, played_mv) in enumerate(positions):
            # Evaluate current position with Stockfish
            info_now = sf.analyse(board, chess.engine.Limit(nodes=sf_nodes))
            score_now = info_now["score"].white().score(mate_score=4000)

            # Evaluate position after Ailen's move to detect blunders
            after = board.copy()
            after.push(played_mv)
            info_after = sf.analyse(after, chess.engine.Limit(nodes=sf_nodes // 2))
            score_after = info_after["score"].white().score(mate_score=4000)

            sign = 1.0 if board.turn == chess.WHITE else -1.0
            drop = (score_now - score_after) * sign
            is_mistake = drop >= mistake_cp

            # Keep all mistakes (weight 2x by duplicating or keeping) + 25% of normal positions
            if is_mistake or (i % 4 == 0):
                rec = analyse_position(
                    sf,
                    board,
                    played_move=None,  # Learn pure Stockfish best lines
                    nodes=sf_nodes,
                    multipv=4,
                    temp=0.03,
                    style_weight=0.0,
                )
                if rec is not None:
                    records.append(rec)
                    if is_mistake:
                        mistakes_found += 1
                        records.append(rec)  # Oversample mistakes 2x

            prev_cp_white = score_now
            if (i + 1) % 100 == 0:
                print(
                    f"Stockfish reviewed {i + 1}/{len(positions)} moves | mistakes={mistakes_found} | saved={len(records)}",
                    flush=True,
                )
    finally:
        sf.quit()

    if records:
        existing = sorted(out_dir.glob("fix_*.bin"))
        next_idx = len(existing)
        shard_path = out_dir / f"fix_{next_idx:04d}.bin"
        arr = np.array(records, dtype=SHARD_DTYPE)
        arr.tofile(shard_path)
        print(f"Saved {len(records)} fix positions ({mistakes_found} mistakes) -> {shard_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Play Ailen self-play games and annotate mistakes with Stockfish")
    parser.add_argument("--weights", type=str, default="weights/ailen-small-v1.onnx")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--ailen-nodes", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sf-nodes", type=int, default=25_000)
    parser.add_argument("--mistake-cp", type=int, default=60)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--pgn-out", type=str, default="data/selfplay_games.pgn")
    parser.add_argument("--out-dir", type=str, default="data/fixes")
    parser.add_argument("--sf-exe", type=str, default=str(DEFAULT_SF))
    args = parser.parse_args()

    positions = play_selfplay_games(
        DEFAULT_AILEN,
        args.weights,
        games=args.games,
        nodes=args.ailen_nodes,
        batch_size=args.batch_size,
        opening_temp=90,
        pgn_out=Path(args.pgn_out),
    )
    annotate_mistakes_with_stockfish(
        positions,
        sf_exe=Path(args.sf_exe),
        out_dir=Path(args.out_dir),
        sf_nodes=args.sf_nodes,
        mistake_cp=args.mistake_cp,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
