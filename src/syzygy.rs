use std::path::Path;

use cozy_chess::Board;
use shakmaty::{fen::Fen, CastlingMode, Chess};
use shakmaty_syzygy::{Tablebase, Wdl};

pub struct SyzygyTables {
    tb: Tablebase<Chess>,
    max_pieces: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TbOutcome {
    Win,
    Draw,
    Loss,
}

impl SyzygyTables {
    pub fn load<P: AsRef<Path>>(dir: P) -> Result<(Self, usize), String> {
        let path = dir.as_ref();
        if !path.exists() {
            return Err(format!("Syzygy directory does not exist: {}", path.display()));
        }
        let mut tb = Tablebase::new();
        let added = tb
            .add_directory(path)
            .map_err(|e| format!("Failed to load Syzygy tables from {}: {e}", path.display()))?;
        let max_pieces = tb.max_pieces();
        if added == 0 || max_pieces == 0 {
            return Err(format!("No Syzygy tablebase files found in {}", path.display()));
        }
        Ok((Self { tb, max_pieces }, added))
    }

    #[inline]
    pub fn max_pieces(&self) -> usize {
        self.max_pieces
    }

    fn to_shakmaty(board: &Board) -> Option<Chess> {
        let fen_str = format!("{board}");
        let fen: Fen = fen_str.parse().ok()?;
        fen.into_position(CastlingMode::Standard).ok()
    }

    /// Probes WDL from `board.side_to_move()`'s perspective.
    pub fn probe_wdl(&self, board: &Board) -> Option<TbOutcome> {
        if board.occupied().len() as usize > self.max_pieces {
            return None;
        }
        let pos = Self::to_shakmaty(board)?;
        match self.tb.probe_wdl_after_zeroing(&pos).ok()? {
            Wdl::Win => Some(TbOutcome::Win),
            Wdl::Loss => Some(TbOutcome::Loss),
            Wdl::Draw | Wdl::CursedWin | Wdl::BlessedLoss => Some(TbOutcome::Draw),
        }
    }

    /// Probes the best DTZ move at the root (returns `(uci_move, outcome)`).
    pub fn best_move(&self, board: &Board) -> Option<(String, TbOutcome)> {
        if board.occupied().len() as usize > self.max_pieces {
            return None;
        }
        let pos = Self::to_shakmaty(board)?;
        let (mv, dtz) = self.tb.best_move(&pos).ok().flatten()?;
        // `best_move` returns DTZ of the resulting position (from opponent's perspective):
        // negative DTZ means the opponent is losing (we are winning).
        let d = dtz.ignore_rounding().0;
        let outcome = if d < 0 {
            TbOutcome::Win
        } else if d > 0 {
            TbOutcome::Loss
        } else {
            TbOutcome::Draw
        };
        Some((mv.to_uci(CastlingMode::Standard).to_string(), outcome))
    }
}
