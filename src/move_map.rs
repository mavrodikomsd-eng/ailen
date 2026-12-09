use cozy_chess::{Color, File, Move, Piece, Rank, Square};

/// Total policy vector size:
/// - `0..4096`: `(from_sq * 64 + to_sq)` in side-to-move perspective (covers all normal moves, castling, and queen promotions)
/// - `4096..4168`: `4096 + from_file * 9 + (df + 1) * 3 + promo_idx` for underpromotions (`Knight`, `Bishop`, `Rook`)
pub const POLICY_SIZE: usize = 4096 + 72;

#[inline]
pub fn flip_square(sq: Square) -> Square {
    Square::index(sq as usize ^ 56)
}

#[inline]
pub fn orient_square(sq: Square, stm: Color) -> Square {
    match stm {
        Color::White => sq,
        Color::Black => flip_square(sq),
    }
}

/// Maps a legal `cozy_chess::Move` (converted to standard king destination for castling)
/// to a canonical policy index in `[0, POLICY_SIZE)` from the side-to-move's perspective.
pub fn move_to_policy_index(mv: Move, stm: Color, is_castle: bool) -> usize {
    let from = orient_square(mv.from, stm);
    let to_std = if is_castle {
        let rank = mv.from.rank();
        let king_dest_file = if mv.to.file() > mv.from.file() {
            File::G
        } else {
            File::C
        };
        Square::new(king_dest_file, rank)
    } else {
        mv.to
    };
    let to = orient_square(to_std, stm);

    if let Some(promo) = mv.promotion {
        let promo_offset = match promo {
            Piece::Knight => Some(0usize),
            Piece::Bishop => Some(1usize),
            Piece::Rook => Some(2usize),
            _ => None, // Queen promotion uses the normal 0..4096 slot
        };
        if let Some(p_idx) = promo_offset {
            let from_file = from.file() as isize;
            let to_file = to.file() as isize;
            let df = (to_file - from_file).clamp(-1, 1) + 1;
            return 4096 + (from.file() as usize) * 9 + (df as usize) * 3 + p_idx;
        }
    }

    (from as usize) * 64 + (to as usize)
}

/// Converts a `cozy_chess::Move` (where castling uses king->rook) into standard UCI string (`e1g1`, `e7e8q`, etc.).
pub fn move_to_uci(mv: Move, is_castle: bool) -> String {
    let to_sq = if is_castle {
        let file = if mv.to.file() > mv.from.file() {
            File::G
        } else {
            File::C
        };
        Square::new(file, mv.from.rank())
    } else {
        mv.to
    };

    let mut s = format!("{}{}", mv.from, to_sq);
    if let Some(promo) = mv.promotion {
        let ch = match promo {
            Piece::Knight => 'n',
            Piece::Bishop => 'b',
            Piece::Rook => 'r',
            Piece::Queen => 'q',
            _ => unreachable!(),
        };
        s.push(ch);
    }
    s
}

/// Helper to check whether `Rank::Seventh` -> `Rank::Eighth` in oriented coordinates.
#[inline]
pub fn is_oriented_promo_rank(sq: Square, stm: Color) -> bool {
    orient_square(sq, stm).rank() == Rank::Eighth
}
