use std::str::FromStr;

use cozy_chess::{
    get_bishop_moves, get_between_rays, get_king_moves, get_knight_moves, get_pawn_attacks,
    get_rook_moves, BitBoard, Board, Color, File, GameStatus, Move, Piece, Rank, Square,
};

/// Number of base input planes per position:
///  0..6  : side-to-move pieces (P, N, B, R, Q, K)
///  6..12 : opponent pieces (P, N, B, R, Q, K)
/// 12..16 : castling rights (our O-O, our O-O-O, opp O-O, opp O-O-O)
/// 16     : en-passant target square (on rank 6 in oriented perspective)
/// 17     : repetition >= 1 (all 1s if current hash appeared before in game history)
/// 18     : halfmove clock normalized (`halfmove_clock as f32 / 100.0`)
/// 19     : constant 1.0 plane (board boundary / bias aid)
pub const INPUT_PLANES: usize = 20;
pub const EXTRA_PLANES: usize = 9;
pub const TOTAL_PLANES: usize = INPUT_PLANES + EXTRA_PLANES;
pub const PLANE_SIZE: usize = 64;
pub const TENSOR_SIZE: usize = INPUT_PLANES * PLANE_SIZE;
pub const TOTAL_TENSOR_SIZE: usize = TOTAL_PLANES * PLANE_SIZE;

const NOT_A_FILE: u64 = 0xFEFE_FEFE_FEFE_FEFEu64;
const NOT_H_FILE: u64 = 0x7F7F_7F7F_7F7F_7F7Fu64;
const RANK_2_MASK: u64 = 0x0000_0000_0000_FF00u64;
const RANK_7_MASK: u64 = 0x00FF_0000_0000_0000u64;

#[inline]
fn add_att(a1: &mut u64, a2: &mut u64, x: u64) {
    *a2 |= *a1 & x;
    *a1 |= x;
}

/// Computes 9 non-local tactical & structural bitboard planes from oriented `0..12` piece bitboards:
/// 0: att_us, 1: att_them, 2: att2_us, 3: att2_them, 4: en_prise,
/// 5: pinned, 6: safe_checks_us, 7: safe_checks_them, 8: passed_pawns.
pub fn extra_planes_from_oriented(p: &[u64; 12]) -> [u64; EXTRA_PLANES] {
    let our_occ = p[0] | p[1] | p[2] | p[3] | p[4] | p[5];
    let opp_occ = p[6] | p[7] | p[8] | p[9] | p[10] | p[11];
    let occ_u64 = our_occ | opp_occ;
    let occ = BitBoard(occ_u64);

    let mut a1_us = 0u64;
    let mut a2_us = 0u64;
    let mut a1_them = 0u64;
    let mut a2_them = 0u64;

    // Pawns (left and right separated so double pawn attacks set a2)
    let p_us_l = (p[0] & NOT_A_FILE) << 7;
    let p_us_r = (p[0] & NOT_H_FILE) << 9;
    let pawn_att_us = p_us_l | p_us_r;
    add_att(&mut a1_us, &mut a2_us, p_us_l);
    add_att(&mut a1_us, &mut a2_us, p_us_r);

    let p_them_l = (p[6] & NOT_A_FILE) >> 9;
    let p_them_r = (p[6] & NOT_H_FILE) >> 7;
    let pawn_att_them = p_them_l | p_them_r;
    add_att(&mut a1_them, &mut a2_them, p_them_l);
    add_att(&mut a1_them, &mut a2_them, p_them_r);

    let mut knight_att_us = 0u64;
    for sq in BitBoard(p[1]) {
        let m = get_knight_moves(sq).0;
        knight_att_us |= m;
        add_att(&mut a1_us, &mut a2_us, m);
    }
    let mut bishop_att_us = 0u64;
    for sq in BitBoard(p[2]) {
        let m = get_bishop_moves(sq, occ).0;
        bishop_att_us |= m;
        add_att(&mut a1_us, &mut a2_us, m);
    }
    let mut rook_att_us = 0u64;
    for sq in BitBoard(p[3]) {
        let m = get_rook_moves(sq, occ).0;
        rook_att_us |= m;
        add_att(&mut a1_us, &mut a2_us, m);
    }
    let mut q_diag_us = 0u64;
    let mut q_ortho_us = 0u64;
    for sq in BitBoard(p[4]) {
        let d = get_bishop_moves(sq, occ).0;
        let o = get_rook_moves(sq, occ).0;
        q_diag_us |= d;
        q_ortho_us |= o;
        add_att(&mut a1_us, &mut a2_us, d | o);
    }
    for sq in BitBoard(p[5]) {
        add_att(&mut a1_us, &mut a2_us, get_king_moves(sq).0);
    }

    let mut knight_att_them = 0u64;
    for sq in BitBoard(p[7]) {
        let m = get_knight_moves(sq).0;
        knight_att_them |= m;
        add_att(&mut a1_them, &mut a2_them, m);
    }
    let mut bishop_att_them = 0u64;
    for sq in BitBoard(p[8]) {
        let m = get_bishop_moves(sq, occ).0;
        bishop_att_them |= m;
        add_att(&mut a1_them, &mut a2_them, m);
    }
    let mut rook_att_them = 0u64;
    for sq in BitBoard(p[9]) {
        let m = get_rook_moves(sq, occ).0;
        rook_att_them |= m;
        add_att(&mut a1_them, &mut a2_them, m);
    }
    let mut q_diag_them = 0u64;
    let mut q_ortho_them = 0u64;
    for sq in BitBoard(p[10]) {
        let d = get_bishop_moves(sq, occ).0;
        let o = get_rook_moves(sq, occ).0;
        q_diag_them |= d;
        q_ortho_them |= o;
        add_att(&mut a1_them, &mut a2_them, d | o);
    }
    for sq in BitBoard(p[11]) {
        add_att(&mut a1_them, &mut a2_them, get_king_moves(sq).0);
    }

    // Plane 24: en_prise (hanging or attacked by lower-value piece)
    let minor_att_them = knight_att_them | bishop_att_them;
    let minor_att_us = knight_att_us | bishop_att_us;
    let our_non_king = our_occ ^ p[5];
    let opp_non_king = opp_occ ^ p[11];
    let en_prise_us = ((p[1] | p[2]) & pawn_att_them)
        | (p[3] & (pawn_att_them | minor_att_them))
        | (p[4] & (pawn_att_them | minor_att_them | rook_att_them))
        | (our_non_king & a1_them & !a1_us);
    let en_prise_them = ((p[7] | p[8]) & pawn_att_us)
        | (p[9] & (pawn_att_us | minor_att_us))
        | (p[10] & (pawn_att_us | minor_att_us | rook_att_us))
        | (opp_non_king & a1_us & !a1_them);
    let en_prise = en_prise_us | en_prise_them;

    // Plane 25: pinned (absolute pins to either king)
    let mut pinned = 0u64;
    if let Some(k_us) = BitBoard(p[5]).next_square() {
        let b_block = get_bishop_moves(k_us, occ) & occ;
        for s in BitBoard(p[8] | p[10]) & get_bishop_moves(k_us, BitBoard(occ_u64 ^ b_block.0)) {
            let between = get_between_rays(k_us, s) & occ;
            if between.len() == 1 {
                pinned |= (between.0) & our_occ;
            }
        }
        let r_block = get_rook_moves(k_us, occ) & occ;
        for s in BitBoard(p[9] | p[10]) & get_rook_moves(k_us, BitBoard(occ_u64 ^ r_block.0)) {
            let between = get_between_rays(k_us, s) & occ;
            if between.len() == 1 {
                pinned |= (between.0) & our_occ;
            }
        }
    }
    if let Some(k_them) = BitBoard(p[11]).next_square() {
        let b_block = get_bishop_moves(k_them, occ) & occ;
        for s in BitBoard(p[2] | p[4]) & get_bishop_moves(k_them, BitBoard(occ_u64 ^ b_block.0)) {
            let between = get_between_rays(k_them, s) & occ;
            if between.len() == 1 {
                pinned |= (between.0) & opp_occ;
            }
        }
        let r_block = get_rook_moves(k_them, occ) & occ;
        for s in BitBoard(p[3] | p[4]) & get_rook_moves(k_them, BitBoard(occ_u64 ^ r_block.0)) {
            let between = get_between_rays(k_them, s) & occ;
            if between.len() == 1 {
                pinned |= (between.0) & opp_occ;
            }
        }
    }

    // Planes 26 & 27: safe checks
    let mut safe_checks_us = 0u64;
    if let Some(k_them) = BitBoard(p[11]).next_square() {
        let safe = !(our_occ | a1_them);
        let push1 = (p[0] << 8) & !occ_u64;
        let push2 = ((p[0] & RANK_2_MASK) << 8 & !occ_u64) << 8 & !occ_u64;
        let pawn_dests = push1 | push2 | (pawn_att_us & opp_occ);
        safe_checks_us |= (get_knight_moves(k_them).0 & knight_att_us
            | get_bishop_moves(k_them, occ).0 & (bishop_att_us | q_diag_us)
            | get_rook_moves(k_them, occ).0 & (rook_att_us | q_ortho_us)
            | get_pawn_attacks(k_them, Color::Black).0 & pawn_dests)
            & safe;
    }

    let mut safe_checks_them = 0u64;
    if let Some(k_us) = BitBoard(p[5]).next_square() {
        let safe = !(opp_occ | a1_us);
        let push1 = (p[6] >> 8) & !occ_u64;
        let push2 = ((p[6] & RANK_7_MASK) >> 8 & !occ_u64) >> 8 & !occ_u64;
        let pawn_dests = push1 | push2 | (pawn_att_them & our_occ);
        safe_checks_them |= (get_knight_moves(k_us).0 & knight_att_them
            | get_bishop_moves(k_us, occ).0 & (bishop_att_them | q_diag_them)
            | get_rook_moves(k_us, occ).0 & (rook_att_them | q_ortho_them)
            | get_pawn_attacks(k_us, Color::White).0 & pawn_dests)
            & safe;
    }

    // Plane 28: passed pawns (both sides)
    let mut passed = 0u64;
    for sq in BitBoard(p[0]) {
        let sq_bb = 1u64 << (sq as u8);
        let adj = sq_bb | ((sq_bb & NOT_A_FILE) >> 1) | ((sq_bb & NOT_H_FILE) << 1);
        let mut span = adj << 8;
        span |= span << 8;
        span |= span << 16;
        span |= span << 32;
        if (span & p[6]) == 0 {
            passed |= sq_bb;
        }
    }
    for sq in BitBoard(p[6]) {
        let sq_bb = 1u64 << (sq as u8);
        let adj = sq_bb | ((sq_bb & NOT_A_FILE) >> 1) | ((sq_bb & NOT_H_FILE) << 1);
        let mut span = adj >> 8;
        span |= span >> 8;
        span |= span >> 16;
        span |= span >> 32;
        if (span & p[0]) == 0 {
            passed |= sq_bb;
        }
    }

    [
        a1_us,
        a1_them,
        a2_us,
        a2_them,
        en_prise,
        pinned,
        safe_checks_us,
        safe_checks_them,
        passed,
    ]
}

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

    /// Encodes the position into `TOTAL_TENSOR_SIZE` floats (`[29, 8, 8]`)
    /// with 20 base planes + 9 tactical/structural planes.
    pub fn to_planes_29(&self, dst: &mut [f32; TOTAL_TENSOR_SIZE]) {
        let base: &mut [f32; TENSOR_SIZE] = (&mut dst[..TENSOR_SIZE])
            .try_into()
            .expect("exact base slice");
        self.to_planes(base);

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
        let mut oriented_bb = [0u64; 12];
        for (p_idx, &piece) in pieces.iter().enumerate() {
            for sq in self.board.pieces(piece) & self.board.colors(stm) {
                let o = crate::move_map::orient_square(sq, stm) as u8;
                oriented_bb[p_idx] |= 1u64 << o;
            }
            for sq in self.board.pieces(piece) & self.board.colors(opp) {
                let o = crate::move_map::orient_square(sq, stm) as u8;
                oriented_bb[6 + p_idx] |= 1u64 << o;
            }
        }

        let extra = extra_planes_from_oriented(&oriented_bb);
        for (e_idx, &bb) in extra.iter().enumerate() {
            let plane_off = (INPUT_PLANES + e_idx) * PLANE_SIZE;
            let mut b = bb;
            while b != 0 {
                let sq = b.trailing_zeros() as usize;
                dst[plane_off + sq] = 1.0;
                b &= b - 1;
            }
        }
    }
}
