import argparse
import random
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

from encoding import (
    MAX_POLICY_TARGETS,
    SHARD_DTYPE,
    cp_to_wdl,
    cp_to_win_prob,
    encode_board_bitboards,
    mate_to_cp,
    move_to_policy_index,
)


def sample_endgame_positions(count: int, seed: int = 123):
    rng = random.Random(seed)
    piece_pool = [chess.PAWN, chess.PAWN, chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
    generated = 0
    while generated < count:
        board = chess.Board.empty()
        wk = rng.randint(0, 63)
        while True:
            bk = rng.randint(0, 63)
            if bk != wk and chess.square_distance(wk, bk) > 1:
                break
        board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))

        n_extra = rng.randint(2, 9)
        occupied = {wk, bk}
        for _ in range(n_extra):
            sq = rng.randint(0, 63)
            if sq in occupied:
                continue
            ptype = rng.choice(piece_pool)
            rank = chess.square_rank(sq)
            if ptype == chess.PAWN and rank in (0, 7):
                continue
            color = chess.WHITE if rng.random() < 0.5 else chess.BLACK
            board.set_piece_at(sq, chess.Piece(ptype, color))
            occupied.add(sq)

        board.turn = chess.WHITE if rng.random() < 0.5 else chess.BLACK
        if board.is_valid() and not board.is_game_over() and board.legal_moves.count() > 1:
            yield board, None
            generated += 1


def sample_random_positions(count: int, min_plies: int = 6, max_plies: int = 44, seed: int = 42):
    rng = random.Random(seed)
    generated = 0
    while generated < count:
        board = chess.Board()
        target_plies = rng.randint(min_plies, max_plies)
        for _ in range(target_plies):
            if board.is_game_over():
                break
            legal = list(board.legal_moves)
            board.push(rng.choice(legal))
        if not board.is_game_over() and board.legal_moves.count() > 1:
            yield board.copy(), None
            generated += 1


def iter_pgn_positions(pgn_path: str, min_ply: int = 6, sample_prob: float = 0.5, seed: int = 42):
    rng = random.Random(seed)
    with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            board = game.board()
            for ply, move in enumerate(game.mainline_moves()):
                if ply >= min_ply and not board.is_game_over() and rng.random() <= sample_prob:
                    yield board.copy(), move
                board.push(move)


def analyse_position(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    played_move: chess.Move | None,
    nodes: int,
    multipv: int,
    temp: float,
    style_weight: float,
):
    infos = engine.analyse(
        board,
        chess.engine.Limit(nodes=nodes),
        multipv=multipv,
    )
    if isinstance(infos, dict):
        infos = [infos]

    moves_data = []
    best_wdl = None
    for idx, info in enumerate(infos[:MAX_POLICY_TARGETS]):
        pv = info.get("pv")
        score = info.get("score")
        if not pv or score is None:
            continue
        mv = pv[0]
        pov = score.pov(board.turn)
        if pov.is_mate():
            cp = mate_to_cp(pov.mate())
        else:
            cp = float(pov.score(mate_score=4000))

        if idx == 0:
            wdl_obj = info.get("wdl")
            if wdl_obj is not None:
                w, d, l = wdl_obj.pov(board.turn)
                s = max(1, w + d + l)
                best_wdl = (w / s, d / s, l / s)
            else:
                best_wdl = cp_to_wdl(cp)

        moves_data.append((mv, cp_to_win_prob(cp)))

    if not moves_data or best_wdl is None:
        return None

    wps = np.array([m[1] for m in moves_data], dtype=np.float64)
    scaled = (wps - wps.max()) / max(temp, 1e-4)
    probs = np.exp(scaled)
    probs /= probs.sum()

    target_map: dict[int, float] = {}
    for (mv, _), p in zip(moves_data, probs):
        idx = move_to_policy_index(board, mv)
        target_map[idx] = target_map.get(idx, 0.0) + float(p) * (1.0 - style_weight if played_move else 1.0)

    if played_move is not None and played_move in board.legal_moves and style_weight > 0.0:
        p_idx = move_to_policy_index(board, played_move)
        target_map[p_idx] = target_map.get(p_idx, 0.0) + style_weight

    sorted_items = sorted(target_map.items(), key=lambda kv: kv[1], reverse=True)[:MAX_POLICY_TARGETS]
    total_p = sum(v for _, v in sorted_items)

    indices = np.zeros(MAX_POLICY_TARGETS, dtype=np.uint16)
    prob_arr = np.zeros(MAX_POLICY_TARGETS, dtype=np.float32)
    for i, (m_idx, prob) in enumerate(sorted_items):
        indices[i] = m_idx
        prob_arr[i] = float(prob / total_p)

    bb = encode_board_bitboards(board, is_repetition=board.is_repetition(2))
    return (
        bb,
        min(255, board.halfmove_clock),
        len(sorted_items),
        0,
        np.array(best_wdl, dtype=np.float32),
        indices,
        prob_arr,
    )


def main():
    parser = argparse.ArgumentParser(description="Generate or re-label Ailen shards using local Stockfish/UCI engine")
    parser.add_argument("--engine", type=str, required=True, help="Path to Stockfish/UCI executable")
    parser.add_argument("--pgn", type=str, default=None, help="Optional PGN file (GM games, gambits, etc.)")
    parser.add_argument("--out-dir", type=str, default="data/stockfish")
    parser.add_argument("--max-positions", type=int, default=100_000)
    parser.add_argument("--shard-size", type=int, default=50_000)
    parser.add_argument("--nodes", type=int, default=20_000)
    parser.add_argument("--multipv", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--temp", type=float, default=0.03)
    parser.add_argument("--style-weight", type=float, default=0.0, help="Blend weight for the PGN player's actual move (e.g. 0.5 for Magnus/Hikaru style)")
    parser.add_argument("--endgames", action="store_true", help="Generate random valid endgame positions (4-11 pieces)")
    parser.add_argument("--weights", type=str, default=None, help="Optional weights path (for Lc0 --weights=...)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [args.engine]
    if args.weights:
        cmd.append(f"--weights={args.weights}")
    engine = chess.engine.SimpleEngine.popen_uci(cmd)
    try:
        engine.configure({"Threads": args.threads})
    except chess.engine.EngineError:
        pass
    try:
        engine.configure({"UCI_ShowWDL": True})
    except chess.engine.EngineError:
        pass

    if args.pgn:
        pos_iter = iter_pgn_positions(args.pgn)
    elif args.endgames:
        pos_iter = sample_endgame_positions(args.max_positions)
    else:
        pos_iter = sample_random_positions(args.max_positions)

    buf = np.zeros(args.shard_size, dtype=SHARD_DTYPE)
    buf_idx = 0
    shard_idx = 0
    total = 0

    try:
        for board, played_move in pos_iter:
            if total >= args.max_positions:
                break
            rec = analyse_position(
                engine,
                board,
                played_move,
                nodes=args.nodes,
                multipv=args.multipv,
                temp=args.temp,
                style_weight=args.style_weight,
            )
            if rec is None:
                continue

            buf[buf_idx] = rec
            buf_idx += 1
            total += 1

            if buf_idx == args.shard_size:
                shard_path = out_dir / f"sf_{shard_idx:04d}.bin"
                buf.tofile(shard_path)
                print(f"Saved {shard_path} ({buf_idx} positions, total={total})")
                shard_idx += 1
                buf_idx = 0

            if total % 5_000 == 0:
                print(f"Annotated {total}/{args.max_positions} positions...")
    finally:
        engine.quit()

    if buf_idx > 0:
        shard_path = out_dir / f"sf_{shard_idx:04d}.bin"
        buf[:buf_idx].tofile(shard_path)
        print(f"Saved {shard_path} ({buf_idx} positions, total={total})")


if __name__ == "__main__":
    main()
