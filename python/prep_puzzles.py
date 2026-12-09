import argparse
import csv
import io
from pathlib import Path

import chess
import chess.engine
import numpy as np
import requests
import zstandard as zstd

from encoding import (
    MAX_POLICY_TARGETS,
    SHARD_DTYPE,
    cp_to_wdl,
    encode_board_bitboards,
    move_to_policy_index,
)
from gen_stockfish import analyse_position

LICHESS_PUZZLE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"

DEFAULT_TACTIC_THEMES = {
    "fork",
    "pin",
    "skewer",
    "discoveredAttack",
    "doubleCheck",
    "sacrifice",
    "deflection",
    "attraction",
    "hangingPiece",
    "trappedPiece",
    "mateIn1",
    "mateIn2",
    "mateIn3",
    "backRankMate",
    "smotheredMate",
}


def iter_csv_rows(input_path: str | None, url: str):
    dctx = zstd.ZstdDecompressor()
    if input_path:
        with open(input_path, "rb") as f:
            with dctx.stream_reader(f) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                yield from csv.DictReader(text_stream)
    else:
        with requests.get(url, stream=True, timeout=30) as resp:
            resp.raise_for_status()
            with dctx.stream_reader(resp.raw) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                yield from csv.DictReader(text_stream)


def puzzle_to_records(row: dict, themes_filter: set[str] | None, min_rating: int):
    try:
        rating = int(row.get("Rating", 0))
    except ValueError:
        return []
    if rating < min_rating:
        return []

    themes_raw = row.get("Themes", "")
    if themes_filter is not None:
        row_themes = set(themes_raw.split())
        if not (row_themes & themes_filter):
            return []

    fen = row.get("FEN", "")
    moves_str = row.get("Moves", "").strip().split()
    if not fen or len(moves_str) < 2:
        return []

    try:
        board = chess.Board(fen)
        setup_mv = chess.Move.from_uci(moves_str[0])
        if setup_mv not in board.legal_moves:
            return []
        board.push(setup_mv)
    except ValueError:
        return []

    is_mate = any(t.startswith("mate") for t in themes_raw.split())
    winning_cp = 1800.0 if is_mate else 450.0
    solver_wdl = cp_to_wdl(winning_cp)

    out = []
    solver_turn = board.turn
    for mv_uci in moves_str[1:]:
        try:
            mv = chess.Move.from_uci(mv_uci)
        except ValueError:
            break
        if mv not in board.legal_moves:
            break

        if board.turn == solver_turn:
            idx = move_to_policy_index(board, mv)
            indices = np.zeros(MAX_POLICY_TARGETS, dtype=np.uint16)
            probs = np.zeros(MAX_POLICY_TARGETS, dtype=np.float32)
            indices[0] = idx
            probs[0] = 1.0
            bb = encode_board_bitboards(board, is_repetition=False)
            out.append(
                (
                    bb,
                    min(255, board.halfmove_clock),
                    1,
                    0,
                    np.array(solver_wdl, dtype=np.float32),
                    indices,
                    probs,
                )
            )

        board.push(mv)

    return out


def main():
    parser = argparse.ArgumentParser(description="Prepare tactical puzzle shards (forks, pins, mates) from Lichess DB")
    parser.add_argument("--input", type=str, default=None, help="Local lichess_db_puzzle.csv.zst (streams if omitted)")
    parser.add_argument("--url", type=str, default=LICHESS_PUZZLE_URL)
    parser.add_argument("--out-dir", type=str, default="data/puzzles")
    parser.add_argument("--max-positions", type=int, default=200_000)
    parser.add_argument("--shard-size", type=int, default=100_000)
    parser.add_argument("--min-rating", type=int, default=1100)
    parser.add_argument("--all-themes", action="store_true", help="Include all puzzle themes instead of tactical focus")
    parser.add_argument("--sf-exe", type=str, default=None, help="Optional Stockfish path for exact WDL & multi-line calibration")
    parser.add_argument("--sf-nodes", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    themes_filter = None if args.all_themes else DEFAULT_TACTIC_THEMES

    sf_engine = None
    if args.sf_exe:
        sf_engine = chess.engine.SimpleEngine.popen_uci(args.sf_exe)
        try:
            sf_engine.configure({"Threads": args.threads, "UCI_ShowWDL": True})
        except chess.engine.EngineError:
            pass

    buf = np.zeros(args.shard_size, dtype=SHARD_DTYPE)
    buf_idx = 0
    shard_idx = 0
    total = 0

    try:
        for row in iter_csv_rows(args.input, args.url):
            if total >= args.max_positions:
                break
            if sf_engine is None:
                recs = puzzle_to_records(row, themes_filter=themes_filter, min_rating=args.min_rating)
            else:
                # Extract puzzle solver boards and let Stockfish calibrate WDL + top moves
                recs = []
                raw_recs = puzzle_to_records(row, themes_filter=themes_filter, min_rating=args.min_rating)
                if raw_recs:
                    fen = row.get("FEN", "")
                    moves_str = row.get("Moves", "").strip().split()
                    board = chess.Board(fen)
                    board.push(chess.Move.from_uci(moves_str[0]))
                    solver_turn = board.turn
                    for mv_uci in moves_str[1:]:
                        mv = chess.Move.from_uci(mv_uci)
                        if mv not in board.legal_moves:
                            break
                        if board.turn == solver_turn:
                            cal = analyse_position(
                                sf_engine,
                                board,
                                played_move=mv,
                                nodes=args.sf_nodes,
                                multipv=3,
                                temp=0.03,
                                style_weight=0.5,
                            )
                            if cal is not None:
                                recs.append(cal)
                        board.push(mv)

            for rec in recs:
                if total >= args.max_positions:
                    break
                buf[buf_idx] = rec
                buf_idx += 1
                total += 1

                if buf_idx == args.shard_size:
                    shard_path = out_dir / f"puzzles_{shard_idx:04d}.bin"
                    buf.tofile(shard_path)
                    print(f"Saved {shard_path} ({buf_idx} positions, total={total})", flush=True)
                    shard_idx += 1
                    buf_idx = 0

                if total % 10_000 == 0:
                    print(f"Processed {total}/{args.max_positions} tactical positions...", flush=True)
    finally:
        if sf_engine is not None:
            sf_engine.quit()

    if buf_idx > 0:
        shard_path = out_dir / f"puzzles_{shard_idx:04d}.bin"
        buf[:buf_idx].tofile(shard_path)
        print(f"Saved {shard_path} ({buf_idx} positions, total={total})", flush=True)


if __name__ == "__main__":
    main()
