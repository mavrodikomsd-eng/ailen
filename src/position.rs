use std::str::FromStr;

use cozy_chess::{Board, Color, File, GameStatus, Move, Piece, Rank, Square};

/// Number of input planes per position:
///  0..6  : side-to-move pieces (P, N, B, R, Q, K)
///  6..12 : opponent pieces (P, N, B, R, Q, K)
/// 12..16 : castling rights (our O-O, our O-O-O, opp O-O, opp O-O-O)
/// 16     : en-passant target square (on rank 6 in oriented perspective)
/// 17     : repetition >= 1 (all 1s if current hash appeared before in game history)
/// 18     : halfmove clock normalized (`halfmove_clock as f32 / 100.0`)
/// 19     : constant 1.0 plane (board boundary / bias aid)
pub const INPUT_PLANES: usize = 20;
pub const PLANE_SIZE: usize = 64;
pub const TENSOR_SIZE: usize = INPUT_PLANES * PLANE_SIZE;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TerminalResult {
    Ongoing,
    Win(Color),
    Draw,
}

#[derive(Clone, Debug)]
pub struct Position {
    pub board: Board,
    pub history: Vec<u64>,
}

impl Default for Position {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Position {
    pub fn startpos() -> Self {
        let board = Board::default();
        let hash = board.hash();
        Self {
            board,
            history: vec![hash],
        }
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let board = Board::from_str(fen).map_err(|e| format!("Invalid FEN '{fen}': {e:?}"))?;
        let hash = board.hash();
        Ok(Self {
            board,
            history: vec![hash],
        })
    }

    #[inline]
    pub fn side_to_move(&self) -> Color {
        self.board.side_to_move()
    }

    #[inline]
    pub fn hash(&self) -> u64 {
        self.board.hash()
    }

    #[inline]
    pub fn is_castle_move(&self, mv: Move) -> bool {
        self.board.piece_on(mv.from) == Some(Piece::King)
            && self.board.color_on(mv.to) == Some(self.board.side_to_move())
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut out = Vec::with_capacity(48);
        self.board.generate_moves(|piece_moves| {
            out.extend(piece_moves);
            false
        });
        out
    }

    pub fn make_move(&mut self, mv: Move) {
        let is_irreversible = self.board.piece_on(mv.from) == Some(Piece::Pawn)
            || (self.board.color_on(mv.to).is_some() && !self.is_castle_move(mv));
        self.board.play_unchecked(mv);
        if is_irreversible {
            // Keep history compact across pawn moves/captures while preserving current hash
            self.history.clear();
        }
        self.history.push(self.board.hash());
    }

    pub fn parse_uci_move(&self, uci: &str) -> Option<Move> {
        let bytes = uci.as_bytes();
        if bytes.len() < 4 {
            return None;
        }
        let from_file = File::index((bytes[0].wrapping_sub(b'a')) as usize);
        let from_rank = Rank::index((bytes[1].wrapping_sub(b'1')) as usize);
        let to_file = File::index((bytes[2].wrapping_sub(b'a')) as usize);
        let to_rank = Rank::index((bytes[3].wrapping_sub(b'1')) as usize);

        if bytes[0] < b'a'
            || bytes[0] > b'h'
            || bytes[1] < b'1'
            || bytes[1] > b'8'
            || bytes[2] < b'a'
            || bytes[2] > b'h'
            || bytes[3] < b'1'
            || bytes[3] > b'8'
        {
            return None;
        }

        let from = Square::new(from_file, from_rank);
        let mut to = Square::new(to_file, to_rank);
        let promo = if bytes.len() >= 5 {
            match bytes[4] {
                b'n' | b'N' => Some(Piece::Knight),
                b'b' | b'B' => Some(Piece::Bishop),
                b'r' | b'R' => Some(Piece::Rook),
                b'q' | b'Q' => Some(Piece::Queen),
                _ => return None,
            }
        } else {
            None
        };

        // Convert standard UCI castling (e1g1 / e1c1 / e8g8 / e8c8) into cozy-chess king->rook
        if self.board.piece_on(from) == Some(Piece::King) {
            let df = (to_file as i8) - (from_file as i8);
            if df == 2 {
                let rights = self.board.castle_rights(self.board.side_to_move());
                if let Some(rook_file) = rights.short {
                    to = Square::new(rook_file, from_rank);
                }
            } else if df == -2 {
                let rights = self.board.castle_rights(self.board.side_to_move());
                if let Some(rook_file) = rights.long {
                    to = Square::new(rook_file, from_rank);
                }
            }
        }

        let candidate = Move {
            from,
            to,
            promotion: promo,
        };

        if self.legal_moves().contains(&candidate) {
            Some(candidate)
        } else {
            None
        }
    }

    pub fn repetition_count(&self) -> usize {
        let cur = self.board.hash();
        self.history.iter().filter(|&&h| h == cur).count()
    }

    pub fn is_insufficient_material(&self) -> bool {
        let all = self.board.occupied();
        let count = all.len();
        if count == 2 {
            return true; // K vs K
        }
        if count == 3 {
            let minor = self.board.pieces(Piece::Knight) | self.board.pieces(Piece::Bishop);
            return !minor.is_empty();
        }
        if count == 4 {
            let bishops = self.board.pieces(Piece::Bishop);
            if bishops.len() == 2
                && self.board.colors(Color::White).len() == 2
                && self.board.colors(Color::Black).len() == 2
            {
                // K+B vs K+B on same square color
                let light = cozy_chess::BitBoard(0x55AA_55AA_55AA_55AAu64);
                let on_light = (bishops & light).len();
                return on_light == 0 || on_light == 2;
            }
        }
        false
    }

    pub fn is_rule_draw(&self) -> bool {
        self.repetition_count() >= 3
            || self.board.halfmove_clock() >= 100
            || self.is_insufficient_material()
    }

    pub fn terminal_result(&self) -> TerminalResult {
        if self.repetition_count() >= 3 || self.board.halfmove_clock() >= 100 {
            return TerminalResult::Draw;
        }
        if self.is_insufficient_material() {
            return TerminalResult::Draw;
        }
        match self.board.status() {
            GameStatus::Ongoing => TerminalResult::Ongoing,
            GameStatus::Won => TerminalResult::Win(!self.board.side_to_move()),
            GameStatus::Drawn => TerminalResult::Draw,
        }
    }

    /// Encodes the position into `TENSOR_SIZE` floats (`[INPUT_PLANES, 8, 8]`)
    /// oriented from the side-to-move's perspective.
    pub fn to_planes(&self, dst: &mut [f32; TENSOR_SIZE]) {
        dst.fill(0.0);
        let stm = self.board.side_to_move();
        let opp = !stm;

        let pieces = [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
            Piece::King,
        ];

        for (p_idx, &piece) in pieces.iter().enumerate() {
            let our_bb = self.board.pieces(piece) & self.board.colors(stm);
            for sq in our_bb {
                let oriented = crate::move_map::orient_square(sq, stm) as usize;
                dst[p_idx * PLANE_SIZE + oriented] = 1.0;
            }

            let opp_bb = self.board.pieces(piece) & self.board.colors(opp);
            for sq in opp_bb {
                let oriented = crate::move_map::orient_square(sq, stm) as usize;
                dst[(6 + p_idx) * PLANE_SIZE + oriented] = 1.0;
            }
        }

        let our_rights = self.board.castle_rights(stm);
        if our_rights.short.is_some() {
            dst[12 * PLANE_SIZE..13 * PLANE_SIZE].fill(1.0);
        }
        if our_rights.long.is_some() {
            dst[13 * PLANE_SIZE..14 * PLANE_SIZE].fill(1.0);
        }

        let opp_rights = self.board.castle_rights(opp);
        if opp_rights.short.is_some() {
            dst[14 * PLANE_SIZE..15 * PLANE_SIZE].fill(1.0);
        }
        if opp_rights.long.is_some() {
            dst[15 * PLANE_SIZE..16 * PLANE_SIZE].fill(1.0);
        }

        if let Some(ep_file) = self.board.en_passant() {
            let ep_rank = match stm {
                Color::White => Rank::Sixth,
                Color::Black => Rank::Third,
            };
            let ep_sq = Square::new(ep_file, ep_rank);
            let oriented = crate::move_map::orient_square(ep_sq, stm) as usize;
            dst[16 * PLANE_SIZE + oriented] = 1.0;
        }

        if self.repetition_count() >= 2 {
            dst[17 * PLANE_SIZE..18 * PLANE_SIZE].fill(1.0);
        }

        let hm = (self.board.halfmove_clock() as f32 / 100.0).clamp(0.0, 1.0);
        dst[18 * PLANE_SIZE..19 * PLANE_SIZE].fill(hm);
        dst[19 * PLANE_SIZE..20 * PLANE_SIZE].fill(1.0);
    }
}
