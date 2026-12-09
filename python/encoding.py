import math
import numpy as np
import chess

INPUT_PLANES = 20
POLICY_SIZE = 4168
MAX_POLICY_TARGETS = 8

SHARD_DTYPE = np.dtype(
    [
        ("planes_bb", np.uint64, (18,)),
        ("halfmove", np.uint8),
        ("num_moves", np.uint8),
        ("pad", np.uint16),
        ("wdl", np.float32, (3,)),
        ("move_indices", np.uint16, (MAX_POLICY_TARGETS,)),
        ("move_probs", np.float32, (MAX_POLICY_TARGETS,)),
    ],
    align=False,
)

_PIECE_ORDER = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
]


def orient_square(sq: int, stm: bool) -> int:
    """Matches Rust `move_map::orient_square`: flips rank if Black (`stm == False`)."""
    return sq if stm == chess.WHITE else (sq ^ 56)


def move_to_policy_index(board: chess.Board, move: chess.Move) -> int:
    """Matches Rust `move_map::move_to_policy_index` 1-to-1."""
    stm = board.turn
    from_sq = orient_square(move.from_square, stm)
    to_sq = orient_square(move.to_square, stm)

    if move.promotion is not None and move.promotion != chess.QUEEN:
        promo_map = {
            chess.KNIGHT: 0,
            chess.BISHOP: 1,
            chess.ROOK: 2,
        }
        p_idx = promo_map[move.promotion]
        from_file = chess.square_file(from_sq)
        to_file = chess.square_file(to_sq)
        df = max(-1, min(1, to_file - from_file)) + 1
        return 4096 + from_file * 9 + df * 3 + p_idx

    return from_sq * 64 + to_sq


def encode_board_bitboards(board: chess.Board, is_repetition: bool = False) -> np.ndarray:
    """Encodes `chess.Board` into 18 uint64 bitboards matching `Position::to_planes`."""
    bb = np.zeros(18, dtype=np.uint64)
    stm = board.turn
    opp = not stm

    for idx, piece_type in enumerate(_PIECE_ORDER):
        our_mask = board.pieces_mask(piece_type, stm)
        while our_mask:
            lsb = our_mask & -our_mask
            sq = lsb.bit_length() - 1
            osq = orient_square(sq, stm)
            bb[idx] |= np.uint64(1 << osq)
            our_mask ^= lsb

        opp_mask = board.pieces_mask(piece_type, opp)
        while opp_mask:
            lsb = opp_mask & -opp_mask
            sq = lsb.bit_length() - 1
            osq = orient_square(sq, stm)
            bb[6 + idx] |= np.uint64(1 << osq)
            opp_mask ^= lsb

    full_plane = np.uint64(0xFFFF_FFFF_FFFF_FFFF)
    if board.has_kingside_castling_rights(stm):
        bb[12] = full_plane
    if board.has_queenside_castling_rights(stm):
        bb[13] = full_plane
    if board.has_kingside_castling_rights(opp):
        bb[14] = full_plane
    if board.has_queenside_castling_rights(opp):
        bb[15] = full_plane

    if board.ep_square is not None:
        osq = orient_square(board.ep_square, stm)
        bb[16] = np.uint64(1 << osq)

    if is_repetition:
        bb[17] = full_plane

    return bb


def unpack_planes_batch(planes_bb: np.ndarray, halfmove: np.ndarray) -> np.ndarray:
    """Unpacks `(B, 18)` uint64 bitboards + `(B,)` halfmove into `(B, 20, 8, 8)` float32."""
    b = planes_bb.shape[0]
    out = np.zeros((b, INPUT_PLANES, 64), dtype=np.float32)
    bit_positions = np.arange(64, dtype=np.uint64)
    # Vectorized bit extraction: (B, 18, 64)
    bits = ((planes_bb[:, :, None] >> bit_positions[None, None, :]) & np.uint64(1)).astype(
        np.float32
    )
    out[:, :18, :] = bits
    out[:, 18, :] = np.clip(halfmove.astype(np.float32)[:, None] / 100.0, 0.0, 1.0)
    out[:, 19, :] = 1.0
    return out.reshape(b, INPUT_PLANES, 8, 8)


def cp_to_win_prob(cp: float) -> float:
    """Standard logistic win probability from centipawns."""
    cp = max(-4000.0, min(4000.0, float(cp)))
    return 1.0 / (1.0 + math.exp(-cp / 350.0))


def cp_to_wdl(cp: float) -> tuple[float, float, float]:
    """Converts centipawn score (from side-to-move's perspective) to `(win, draw, loss)`."""
    wp = cp_to_win_prob(cp)
    draw_prob = max(0.02, min(0.35, 0.32 * math.exp(-((abs(cp) / 320.0) ** 2))))
    w = max(0.0, min(1.0, wp * (1.0 - draw_prob)))
    l = max(0.0, min(1.0, (1.0 - wp) * (1.0 - draw_prob)))
    d = max(0.0, 1.0 - w - l)
    return (w, d, l)


def mate_to_cp(mate_in: int) -> float:
    """Converts mate-in-N (positive = side-to-move mates) to bounded centipawns."""
    if mate_in > 0:
        return max(1500.0, 4000.0 - 80.0 * mate_in)
    return min(-1500.0, -4000.0 - 80.0 * mate_in)
