#[path = "polyglot_keys.rs"]
mod polyglot_keys;

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use cozy_chess::{Color, File as ChessFile, Move, Piece, Rank, Square};
use rand::Rng;

use crate::position::Position;
use polyglot_keys::POLYGLOT_RANDOM_64;

#[derive(Clone, Copy, Debug)]
pub struct BookEntry {
    pub key: u64,
    pub raw_move: u16,
    pub weight: u16,
    pub learn: u32,
}

pub struct PolyglotBook {
    entries: Vec<BookEntry>,
}

impl PolyglotBook {
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        let len = meta.len() as usize;
        if len % 16 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Polyglot book size is not a multiple of 16 bytes",
            ));
        }

        let mut buf = Vec::with_capacity(len);
        file.read_to_end(&mut buf)?;

        let mut entries = Vec::with_capacity(len / 16);
        for chunk in buf.chunks_exact(16) {
            let key = u64::from_be_bytes(chunk[0..8].try_into().unwrap());
            let raw_move = u16::from_be_bytes(chunk[8..10].try_into().unwrap());
            let weight = u16::from_be_bytes(chunk[10..12].try_into().unwrap());
            let learn = u32::from_be_bytes(chunk[12..16].try_into().unwrap());
            entries.push(BookEntry {
                key,
                raw_move,
                weight,
                learn,
            });
        }

        Ok(Self { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn lookup(&self, key: u64) -> &[BookEntry] {
        let start = self.entries.partition_point(|e| e.key < key);
        if start >= self.entries.len() || self.entries[start].key != key {
            return &[];
        }
        let mut end = start + 1;
        while end < self.entries.len() && self.entries[end].key == key {
            end += 1;
        }
        &self.entries[start..end]
    }

    pub fn probe_move(&self, pos: &Position) -> Option<Move> {
        let key = polyglot_hash(pos);
        let candidates = self.lookup(key);
        if candidates.is_empty() {
            return None;
        }

        let legal = pos.legal_moves();
        let mut valid: Vec<(Move, u32)> = Vec::new();
        let mut total_weight: u32 = 0;

        for entry in candidates {
            if let Some(mv) = decode_polyglot_move(pos, entry.raw_move) {
                if legal.contains(&mv) {
                    let w = (entry.weight as u32).max(1);
                    total_weight = total_weight.saturating_add(w);
                    valid.push((mv, w));
                }
            }
        }

        if valid.is_empty() {
            return None;
        }

        let mut rng = rand::thread_rng();
        let mut pick = rng.gen_range(0..total_weight);
        for (mv, w) in valid {
            if pick < w {
                return Some(mv);
            }
            pick -= w;
        }
        None
    }
}

pub fn polyglot_hash(pos: &Position) -> u64 {
    let board = &pos.board;
    let mut hash = 0u64;

    let pieces = [
        (Piece::Pawn, 0usize),
        (Piece::Knight, 2),
        (Piece::Bishop, 4),
        (Piece::Rook, 6),
        (Piece::Queen, 8),
        (Piece::King, 10),
    ];

    for (piece, base) in pieces {
        for sq in board.pieces(piece) & board.colors(Color::Black) {
            let idx = 64 * base + (sq.rank() as usize) * 8 + (sq.file() as usize);
            hash ^= POLYGLOT_RANDOM_64[idx];
        }
        for sq in board.pieces(piece) & board.colors(Color::White) {
            let idx = 64 * (base + 1) + (sq.rank() as usize) * 8 + (sq.file() as usize);
            hash ^= POLYGLOT_RANDOM_64[idx];
        }
    }

    let w_rights = board.castle_rights(Color::White);
    if w_rights.short.is_some() {
        hash ^= POLYGLOT_RANDOM_64[768];
    }
    if w_rights.long.is_some() {
        hash ^= POLYGLOT_RANDOM_64[769];
    }

    let b_rights = board.castle_rights(Color::Black);
    if b_rights.short.is_some() {
        hash ^= POLYGLOT_RANDOM_64[770];
    }
    if b_rights.long.is_some() {
        hash ^= POLYGLOT_RANDOM_64[771];
    }

    // Polyglot hashes en-passant file ONLY if an enemy pawn can actually capture on it
    if let Some(ep_file) = board.en_passant() {
        let stm = board.side_to_move();
        let pawn_rank = match stm {
            Color::White => Rank::Fifth,
            Color::Black => Rank::Fourth,
        };
        let our_pawns = board.pieces(Piece::Pawn) & board.colors(stm);
        let f_idx = ep_file as usize;
        let has_capturer = (f_idx > 0
            && our_pawns.has(Square::new(ChessFile::index(f_idx - 1), pawn_rank)))
            || (f_idx < 7
                && our_pawns.has(Square::new(ChessFile::index(f_idx + 1), pawn_rank)));
        if has_capturer {
            hash ^= POLYGLOT_RANDOM_64[772 + f_idx];
        }
    }

    if board.side_to_move() == Color::White {
        hash ^= POLYGLOT_RANDOM_64[780];
    }

    hash
}

fn decode_polyglot_move(pos: &Position, raw: u16) -> Option<Move> {
    let to_file = (raw & 0x7) as usize;
    let to_rank = ((raw >> 3) & 0x7) as usize;
    let from_file = ((raw >> 6) & 0x7) as usize;
    let from_rank = ((raw >> 9) & 0x7) as usize;
    let promo_bits = (raw >> 12) & 0x7;

    let from = Square::new(ChessFile::index(from_file), Rank::index(from_rank));
    let mut to = Square::new(ChessFile::index(to_file), Rank::index(to_rank));
    let promotion = match promo_bits {
        0 => None,
        1 => Some(Piece::Knight),
        2 => Some(Piece::Bishop),
        3 => Some(Piece::Rook),
        4 => Some(Piece::Queen),
        _ => return None,
    };

    // Polyglot encodes castling as king->rook (which matches cozy-chess!),
    // but guard standard e1g1/e1c1 too just in case.
    if pos.board.piece_on(from) == Some(Piece::King) {
        let df = (to_file as i8) - (from_file as i8);
        let rights = pos.board.castle_rights(pos.board.side_to_move());
        if df == 2 {
            if let Some(rf) = rights.short {
                to = Square::new(rf, Rank::index(from_rank));
            }
        } else if df == -2 {
            if let Some(rf) = rights.long {
                to = Square::new(rf, Rank::index(from_rank));
            }
        }
    }

    Some(Move {
        from,
        to,
        promotion,
    })
}
