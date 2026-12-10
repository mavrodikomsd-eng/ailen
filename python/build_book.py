import argparse
import struct
from collections import defaultdict
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import chess.polyglot

DEFAULT_SF = Path(r"C:\gitt\chess-analyzer\engines\stockfish.exe")


def encode_polyglot_move(board: chess.Board, move: chess.Move) -> int:
    from_sq = move.from_square
    to_sq = move.to_square
    if board.is_castling(move):
        if to_sq > from_sq:
            to_sq = chess.square(7, chess.square_rank(from_sq))
        else:
            to_sq = chess.square(0, chess.square_rank(from_sq))
    promo = 0
    if move.promotion:
        promo_map = {chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
        promo = promo_map.get(move.promotion, 0)
    return (promo << 12) | (from_sq << 6) | to_sq


def add_pgn_to_book(
    pgn_path: Path,
    book_counts: dict[int, dict[int, int]],
    max_plies: int,
    win_weight: int,
    draw_weight: int,
    max_games: int | None = None,
):
    if not pgn_path.exists():
        print(f"Skip missing {pgn_path}")
        return 0
    games_read = 0
    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        while True:
            if max_games is not None and games_read >= max_games:
                break
            game = chess.pgn.read_game(f)
            if game is None:
                break
            games_read += 1
            res = game.headers.get("Result", "*")
            if res not in ("1-0", "0-1", "1/2-1/2"):
                continue

            board = game.board()
            for ply, mv in enumerate(game.mainline_moves()):
                if ply >= max_plies:
                    break
                w_add = 0
                if res == "1/2-1/2":
                    w_add = draw_weight
                elif (res == "1-0" and board.turn == chess.WHITE) or (res == "0-1" and board.turn == chess.BLACK):
                    w_add = win_weight
                if w_add > 0 and mv in board.legal_moves:
                    key = chess.polyglot.zobrist_hash(board)
                    raw_mv = encode_polyglot_move(board, mv)
                    book_counts[key][raw_mv] += w_add
                board.push(mv)
    print(f"Loaded {games_read} games from {pgn_path.name}", flush=True)
    return games_read


def inject_alien_gambit_theory(sf_exe: Path, book_counts: dict[int, dict[int, int]]):
    """Uses Stockfish to compute rock-solid Black defenses against Alien Gambit + key White lines."""
    if not sf_exe.exists():
        print("Stockfish not found; skipping Alien Gambit theory injection")
        return

    sf = chess.engine.SimpleEngine.popen_uci(str(sf_exe))
    try:
        sf.configure({"Threads": 4})

        # 1) After 1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4 Nf6 5.Ng5: Black's strongest defense (5...Bf5)
        #    Plus deep defense if Black ever reaches 5...h6 6.Nxf7 Kxf7 7.{Bc4+, Nf3, c3}
        base = ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5"]
        b = chess.Board()
        for u in base:
            b.push_uci(u)
        info = sf.analyse(b, chess.engine.Limit(nodes=80_000))
        best_5 = info["pv"][0]
        k5 = chess.polyglot.zobrist_hash(b)
        book_counts[k5][encode_polyglot_move(b, best_5)] += 5000
        print(f"Alien Gambit defense after 5.Ng5 -> {b.san(best_5)} ({info['score'].relative})", flush=True)

        # Follow-up 4 plies after 5...Bf5
        b_def = b.copy()
        b_def.push(best_5)
        for reply in ["g1f3", "f1c4", "f1d3"]:
            mv_w = chess.Move.from_uci(reply)
            if mv_w in b_def.legal_moves:
                b2 = b_def.copy()
                b2.push(mv_w)
                inf2 = sf.analyse(b2, chess.engine.Limit(nodes=60_000))
                bm2 = inf2["pv"][0]
                book_counts[chess.polyglot.zobrist_hash(b2)][encode_polyglot_move(b2, bm2)] += 4000

        # Also cover 5...h6 6.Nxf7 Kxf7 7.{Bc4+, Nf3, c3} in case reached from transposition
        b_sac = b.copy()
        b_sac.push_uci("h7h6")
        b_sac.push_uci("g5f7")
        b_sac.push_uci("e8f7")
        for w7 in ["f1c4", "g1f3", "c2c3", "f1d3"]:
            mv7 = chess.Move.from_uci(w7)
            if mv7 in b_sac.legal_moves:
                b3 = b_sac.copy()
                b3.push(mv7)
                inf3 = sf.analyse(b3, chess.engine.Limit(nodes=80_000))
                bm3 = inf3["pv"][0]
                book_counts[chess.polyglot.zobrist_hash(b3)][encode_polyglot_move(b3, bm3)] += 5000
                # One more ply of Black defense
                b4 = b3.copy()
                b4.push(bm3)
                inf4 = sf.analyse(b4, chess.engine.Limit(nodes=60_000))
                for w_reply in inf4["pv"][:1]:
                    b5 = b4.copy()
                    b5.push(w_reply)
                    inf5 = sf.analyse(b5, chess.engine.Limit(nodes=60_000))
                    bm5 = inf5["pv"][0]
                    book_counts[chess.polyglot.zobrist_hash(b5)][encode_polyglot_move(b5, bm5)] += 3000
    finally:
        sf.quit()


def write_polyglot_book(book_counts: dict[int, dict[int, int]], out_path: Path, min_weight: int = 3, max_moves_per_pos: int = 3):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for key, moves_map in book_counts.items():
        filtered = [(rm, w) for rm, w in moves_map.items() if w >= min_weight]
        if not filtered:
            continue
        filtered.sort(key=lambda x: x[1], reverse=True)
        filtered = filtered[:max_moves_per_pos]
        top_w = filtered[0][1]
        for rm, w in filtered:
            if w * 6 < top_w:
                continue
            scaled = max(1, min(65535, w))
            entries.append((key, rm, scaled, 0))

    entries.sort(key=lambda e: (e[0], -e[2], e[1]))
    with open(out_path, "wb") as f:
        for key, rm, w, learn in entries:
            f.write(struct.pack(">QHHI", key, rm, w, learn))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved Polyglot book {out_path} ({len(entries):,} entries, {size_mb:.2f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build Ailen Polyglot opening book from GM + Witty gambits + Stockfish defenses")
    parser.add_argument("--out", type=str, default="books/ailen.bin")
    parser.add_argument("--sf-exe", type=str, default=str(DEFAULT_SF))
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    book_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    add_pgn_to_book(root / "data/gm/gm_games.pgn", book_counts, max_plies=16, win_weight=3, draw_weight=1)
    add_pgn_to_book(root / "data/magnus/magnus_best.pgn", book_counts, max_plies=18, win_weight=4, draw_weight=1)
    add_pgn_to_book(root / "data/witty/witty_chesscom.pgn", book_counts, max_plies=12, win_weight=2, draw_weight=0)
    inject_alien_gambit_theory(Path(args.sf_exe), book_counts)

    write_polyglot_book(book_counts, root / args.out)


if __name__ == "__main__":
    main()
