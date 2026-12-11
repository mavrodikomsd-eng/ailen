use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves,
    BitBoard, Color, GameStatus, Move, Piece, Square,
};
use rand::Rng;

use crate::eval::{BatchEvalOutput, Evaluator};
use crate::move_map::{move_to_policy_index, move_to_uci, POLICY_SIZE};
use crate::position::{Position, PLANE_SIZE, TENSOR_SIZE, TOTAL_TENSOR_SIZE};
use crate::syzygy::{SyzygyTables, TbOutcome};

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub cpuct: f32,
    pub fpu_reduction: f32,
    pub batch_size: usize,
    pub virtual_loss: f32,
    pub contempt: f32,
    pub multipv: usize,
    /// Sampling temperature for the first `temp_plies` half-moves (0.0 = deterministic).
    pub opening_temp: f32,
    pub temp_plies: usize,
    pub endgame_shaping: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            cpuct: 1.75,
            fpu_reduction: 0.25,
            batch_size: 64,
            virtual_loss: 1.0,
            contempt: 0.0,
            multipv: 1,
            opening_temp: 0.0,
            temp_plies: 12,
            endgame_shaping: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub max_nodes: Option<u64>,
    pub max_time_ms: Option<u64>,
    pub max_depth: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct PvLine {
    pub multipv: usize,
    pub visits: u32,
    pub cp: i32,
    pub wdl_mille: [u32; 3],
    pub moves: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub best_move_uci: String,
    pub ponder_uci: Option<String>,
    pub total_nodes: u64,
    pub elapsed_ms: u64,
    pub nps: u64,
    pub seldepth: usize,
    pub lines: Vec<PvLine>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum NodeState {
    Unexpanded,
    Expanded,
    /// Terminal value from the PARENT's perspective (`+1.0` = parent wins, `0.0` = draw, `-1.0` = parent loses).
    Terminal(f32, [f32; 3]),
}

#[derive(Clone, Debug)]
struct Node {
    mv: Option<Move>,
    is_castle: bool,
    prior: f32,
    visits: u32,
    virtual_loss: u32,
    /// Sum of values from the PARENT's perspective (`[-1, 1]`).
    value_sum: f64,
    children_start: usize,
    children_len: usize,
    state: NodeState,
}

impl Node {
    fn new(mv: Option<Move>, is_castle: bool, prior: f32) -> Self {
        Self {
            mv,
            is_castle,
            prior,
            visits: 0,
            virtual_loss: 0,
            value_sum: 0.0,
            children_start: 0,
            children_len: 0,
            state: NodeState::Unexpanded,
        }
    }

    #[inline]
    fn q_parent(&self) -> f64 {
        if self.visits == 0 {
            0.0
        } else {
            self.value_sum / (self.visits as f64)
        }
    }
}

const TT_SLOTS: usize = 65_536;
const TT_MASK: usize = TT_SLOTS - 1;
const TT_PRIORS_CAP: usize = 2_097_152;

#[derive(Clone, Copy, Default)]
struct TtSlot {
    hash: u64,
    wdl: [f32; 3],
    offset: u32,
    len: u16,
    gen_tag: u16,
}

#[inline]
fn gives_check_candidate(board: &cozy_chess::Board, mv: Move, opp_king: Square) -> bool {
    let piece = board.piece_on(mv.from);
    let direct = match mv.promotion.or(piece) {
        Some(Piece::Knight) => get_knight_moves(mv.to).has(opp_king),
        Some(Piece::Pawn) => get_pawn_attacks(mv.to, board.side_to_move()).has(opp_king),
        Some(Piece::King) => return true,
        Some(Piece::Bishop) => get_bishop_moves(mv.to, BitBoard::EMPTY).has(opp_king),
        Some(Piece::Rook) => get_rook_moves(mv.to, BitBoard::EMPTY).has(opp_king),
        Some(Piece::Queen) => {
            (get_bishop_moves(mv.to, BitBoard::EMPTY) | get_rook_moves(mv.to, BitBoard::EMPTY))
                .has(opp_king)
        }
        None => false,
    };
    if direct {
        return true;
    }
    let aligned =
        get_bishop_moves(opp_king, BitBoard::EMPTY) | get_rook_moves(opp_king, BitBoard::EMPTY);
    aligned.has(mv.from)
}

pub struct MctsEngine {
    nodes: Vec<Node>,
    root_wdl: Vec<[f64; 3]>,
    tt: Vec<TtSlot>,
    tt_priors: Vec<(u16, f32)>,
    tt_gen: u16,
    last_root_board: Option<cozy_chess::Board>,
    root_stm: Color,
}

impl Default for MctsEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MctsEngine {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(65_536),
            root_wdl: Vec::with_capacity(64),
            tt: vec![TtSlot::default(); TT_SLOTS],
            tt_priors: Vec::with_capacity(262_144),
            tt_gen: 1,
            last_root_board: None,
            root_stm: Color::White,
        }
    }

    #[inline]
    fn signed_contempt(&self, cfg: &SearchConfig, stm: Color) -> f32 {
        if stm == self.root_stm {
            cfg.contempt
        } else {
            -cfg.contempt
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root_wdl.clear();
        self.tt_gen = self.tt_gen.wrapping_add(1).max(1);
        self.tt_priors.clear();
        self.last_root_board = None;
    }

    fn reset_root_wdl(&mut self) {
        self.root_wdl.clear();
        if let Some(root) = self.nodes.first() {
            self.root_wdl.resize(root.children_len, [0.0; 3]);
        }
    }

    fn retarget_subtree(&mut self, sub_root: usize) {
        let mut new_nodes = Vec::with_capacity(self.nodes.len().max(1024));
        let mut root = self.nodes[sub_root].clone();
        root.mv = None;
        root.prior = 1.0;
        root.virtual_loss = 0;
        new_nodes.push(root);

        let mut idx = 0usize;
        while idx < new_nodes.len() {
            let old_start = new_nodes[idx].children_start;
            let old_len = new_nodes[idx].children_len;
            if old_len > 0 && matches!(new_nodes[idx].state, NodeState::Expanded) {
                let new_start = new_nodes.len();
                new_nodes[idx].children_start = new_start;
                for child in &self.nodes[old_start..old_start + old_len] {
                    let mut c = child.clone();
                    c.virtual_loss = 0;
                    new_nodes.push(c);
                }
            } else {
                new_nodes[idx].children_start = 0;
                new_nodes[idx].children_len = 0;
            }
            idx += 1;
        }
        self.nodes = new_nodes;
        self.reset_root_wdl();
        // Keep `self.tt` across moves (index-independent Zobrist policy+WDL cache)
    }

    fn try_reuse_tree(&mut self, root_pos: &Position) -> bool {
        if self.nodes.is_empty() || root_pos.repetition_count() > 0 {
            return false;
        }
        let Some(prev_board) = self.last_root_board.as_ref() else {
            return false;
        };
        let target_hash = root_pos.board.hash();
        let mut found: Option<usize> = None;

        if prev_board.hash() == target_hash {
            found = Some(0);
        } else if matches!(self.nodes[0].state, NodeState::Expanded) {
            let c_start = self.nodes[0].children_start;
            let c_end = c_start + self.nodes[0].children_len;
            'search: for c_idx in c_start..c_end {
                let Some(mv1) = self.nodes[c_idx].mv else { continue };
                let mut b1 = prev_board.clone();
                b1.play_unchecked(mv1);
                if b1.hash() == target_hash {
                    found = Some(c_idx);
                    break 'search;
                }
                if matches!(self.nodes[c_idx].state, NodeState::Expanded) {
                    let gc_start = self.nodes[c_idx].children_start;
                    let gc_end = gc_start + self.nodes[c_idx].children_len;
                    for gc_idx in gc_start..gc_end {
                        let Some(mv2) = self.nodes[gc_idx].mv else { continue };
                        let mut b2 = b1.clone();
                        b2.play_unchecked(mv2);
                        if b2.hash() == target_hash {
                            found = Some(gc_idx);
                            break 'search;
                        }
                    }
                }
            }
        }

        let Some(sub_root) = found else {
            return false;
        };
        if !matches!(self.nodes[sub_root].state, NodeState::Expanded)
            || self.nodes[sub_root].visits == 0
        {
            return false;
        }
        if sub_root == 0 {
            for n in &mut self.nodes {
                n.virtual_loss = 0;
            }
            self.reset_root_wdl();
            return true;
        }
        self.retarget_subtree(sub_root);
        true
    }

    pub fn search(
        &mut self,
        root_pos: &Position,
        evaluator: &dyn Evaluator,
        cfg: &SearchConfig,
        limits: &SearchLimits,
        stop_flag: &AtomicBool,
    ) -> SearchResult {
        self.search_with_syzygy(root_pos, evaluator, cfg, limits, stop_flag, None)
    }

    pub fn search_with_syzygy(
        &mut self,
        root_pos: &Position,
        evaluator: &dyn Evaluator,
        cfg: &SearchConfig,
        limits: &SearchLimits,
        stop_flag: &AtomicBool,
        syzygy: Option<&SyzygyTables>,
    ) -> SearchResult {
        let start = Instant::now();
        self.root_stm = root_pos.side_to_move();
        let legal = root_pos.legal_moves();
        if legal.is_empty() {
            self.clear();
            return SearchResult {
                best_move: None,
                best_move_uci: "0000".to_string(),
                ponder_uci: None,
                total_nodes: 0,
                elapsed_ms: 0,
                nps: 0,
                seldepth: 0,
                lines: Vec::new(),
            };
        }

        let reused = self.try_reuse_tree(root_pos);
        let mut total_evals: u64 = if reused {
            0
        } else {
            self.nodes.clear();
            // Create and immediately evaluate root
            self.nodes.push(Node::new(None, false, 1.0));
            let root_eval = evaluator.evaluate_batch(&[root_pos]);
            let root_parent_val = self.expand_node(
                0,
                root_pos,
                &root_eval[0].policy_logits,
                root_eval[0].wdl,
                cfg,
                syzygy,
            );
            // Seed root visit/value so batch 1 uses exact root FPU instead of -0.25
            self.nodes[0].visits = 1;
            self.nodes[0].value_sum = root_parent_val as f64;
            self.reset_root_wdl();
            1
        };
        let mut seldepth: usize = 1;
        let max_nodes = limits.max_nodes.unwrap_or(u64::MAX);
        let batch_target = if limits.max_nodes.is_some() {
            cfg.batch_size.min((max_nodes / 8).max(16) as usize).max(1)
        } else if let Some(ms) = limits.max_time_ms {
            let cap = if ms <= 1200 {
                64
            } else if ms <= 3000 {
                128
            } else {
                256
            };
            cfg.batch_size.min(cap).max(1)
        } else {
            cfg.batch_size.max(1)
        };

        struct PendingLeaf {
            node_idx: usize,
            path: Vec<usize>,
            pos: Position,
        }

        let mut pending: Vec<PendingLeaf> = (0..batch_target)
            .map(|_| PendingLeaf {
                node_idx: 0,
                path: Vec::with_capacity(64),
                pos: Position {
                    board: root_pos.board.clone(),
                    history: Vec::with_capacity(root_pos.history.len() + 64),
                },
            })
            .collect();
        let mut pending_len: usize;
        let mut pending_set: HashSet<usize> = HashSet::with_capacity(batch_target);
        let mut eval_out = BatchEvalOutput::default();

        let ply = (root_pos.board.fullmove_number() as usize).saturating_sub(1) * 2
            + usize::from(root_pos.side_to_move() == Color::Black);
        let allow_temp = cfg.opening_temp > 0.0 && ply < cfg.temp_plies;

        let should_stop = |engine: &MctsEngine, evals: u64| -> bool {
            if evals >= max_nodes || stop_flag.load(Ordering::Relaxed) {
                return true;
            }
            if let Some(ms) = limits.max_time_ms {
                let elapsed = start.elapsed().as_millis() as u64;
                if elapsed >= ms {
                    return true;
                }
                if limits.max_nodes.is_none()
                    && !allow_temp
                    && evals >= 512
                    && elapsed >= (ms * 45 / 100)
                    && engine.should_stop_early_lcb()
                {
                    return true;
                }
            }
            false
        };

        let mut collect_into = |engine: &mut MctsEngine,
                            leaves: &mut [PendingLeaf],
                            mut planes_buf: Option<&mut Vec<f32>>,
                            total_evals_ref: &mut u64,
                            seldepth_ref: &mut usize,
                            in_flight_evals: u64|
         -> usize {
            let cur_batch = if engine.nodes.len() < 128 {
                batch_target.min(32)
            } else if engine.nodes.len() < 512 {
                batch_target.min(64)
            } else {
                batch_target
            };

            let mut len = 0usize;
            pending_set.clear();
            let max_attempts = cur_batch * 2;
            for _ in 0..max_attempts {
                if len >= cur_batch || *total_evals_ref + in_flight_evals + (len as u64) >= max_nodes {
                    break;
                }

                let slot = &mut leaves[len];
                let leaf_idx = engine.select_leaf_into(root_pos, cfg, &mut slot.pos, &mut slot.path);
                *seldepth_ref = (*seldepth_ref).max(slot.path.len());

                match engine.nodes[leaf_idx].state {
                    NodeState::Terminal(val_parent, wdl_node) => {
                        engine.backup_path(&leaves[len].path, val_parent, wdl_node, true);
                        *total_evals_ref += 1;
                    }
                    NodeState::Unexpanded => {
                        if pending_set.contains(&leaf_idx) {
                            engine.remove_virtual_loss(&leaves[len].path);
                            if len >= (cur_batch / 2).max(1) {
                                break;
                            }
                            continue;
                        }
                        let slot_ro = &leaves[len];
                        if slot_ro.pos.repetition_count() == 0 && slot_ro.pos.board.halfmove_clock() < 60 {
                            let h = slot_ro.pos.board.hash();
                            let tt_entry = engine.tt[(h as usize) & TT_MASK];
                            if tt_entry.gen_tag == engine.tt_gen
                                && tt_entry.hash == h
                                && (tt_entry.offset as usize) + (tt_entry.len as usize)
                                    <= engine.tt_priors.len()
                            {
                                let val_parent = engine.expand_from_cache(
                                    leaf_idx,
                                    &leaves[len].pos,
                                    tt_entry,
                                    cfg,
                                );
                                engine.backup_path(
                                    &leaves[len].path,
                                    val_parent,
                                    tt_entry.wdl,
                                    true,
                                );
                                *total_evals_ref += 1;
                                continue;
                            }
                        }
                        if let Some(pbuf) = planes_buf.as_deref_mut() {
                            let tsize = evaluator.input_planes() * PLANE_SIZE;
                            let offset = len * tsize;
                            if pbuf.len() < offset + tsize {
                                pbuf.resize(offset + tsize, 0.0);
                            }
                            if tsize == TOTAL_TENSOR_SIZE {
                                let dst: &mut [f32; TOTAL_TENSOR_SIZE] =
                                    (&mut pbuf[offset..offset + TOTAL_TENSOR_SIZE])
                                        .try_into()
                                        .expect("exact 29-plane slice");
                                leaves[len].pos.to_planes_29(dst);
                            } else {
                                let dst: &mut [f32; TENSOR_SIZE] =
                                    (&mut pbuf[offset..offset + TENSOR_SIZE])
                                        .try_into()
                                        .expect("exact 20-plane slice");
                                leaves[len].pos.to_planes(dst);
                            }
                        }
                        pending_set.insert(leaf_idx);
                        leaves[len].node_idx = leaf_idx;
                        len += 1;
                    }
                    NodeState::Expanded => {
                        engine.remove_virtual_loss(&leaves[len].path);
                        break;
                    }
                }
            }
            len
        };

        while !should_stop(self, total_evals) {
            pending_len = collect_into(
                self,
                &mut pending,
                None,
                &mut total_evals,
                &mut seldepth,
                0,
            );
            if pending_len == 0 {
                if total_evals >= max_nodes {
                    break;
                }
                continue;
            }
            let pos_refs: Vec<&Position> = pending[..pending_len].iter().map(|p| &p.pos).collect();
            evaluator.evaluate_batch_flat(&pos_refs, &mut eval_out);

            for (i, leaf) in pending[..pending_len].iter().enumerate() {
                let p_start = i * POLICY_SIZE;
                let policy_slice = &eval_out.policy_logits[p_start..p_start + POLICY_SIZE];
                let wdl = eval_out.wdl[i];
                let val_parent =
                    self.expand_node(leaf.node_idx, &leaf.pos, policy_slice, wdl, cfg, syzygy);
                self.backup_path(&leaf.path, val_parent, wdl, true);
                total_evals += 1;
            }
        }

        let elapsed_ms = start.elapsed().as_millis() as u64;
        let nps = if elapsed_ms > 0 {
            total_evals.saturating_mul(1000) / elapsed_ms
        } else {
            total_evals.saturating_mul(1000)
        };

        self.last_root_board = Some(root_pos.board.clone());
        self.build_result(cfg, allow_temp, total_evals, elapsed_ms, nps, seldepth)
    }

    fn select_leaf_into(
        &mut self,
        root_pos: &Position,
        cfg: &SearchConfig,
        pos: &mut Position,
        path: &mut Vec<usize>,
    ) -> usize {
        let mut cur_idx = 0usize;
        pos.board = root_pos.board.clone();
        pos.history.clear();
        pos.history.extend_from_slice(&root_pos.history);
        path.clear();
        path.push(0);

        loop {
            let node = &self.nodes[cur_idx];
            if !matches!(node.state, NodeState::Expanded) || node.children_len == 0 {
                return cur_idx;
            }

            let start = node.children_start;
            let end = start + node.children_len;

            let parent_visits = (node.visits + node.virtual_loss).max(1) as f64;
            let sqrt_parent = parent_visits.sqrt();
            let parent_q = if node.visits > 0 {
                // Convert parent's own value from child's perspective
                -(node.value_sum / node.visits as f64)
            } else {
                0.0
            };
            let mut visited_policy = 0.0f64;
            for c_idx in start..end {
                let c = &self.nodes[c_idx];
                if c.visits + c.virtual_loss > 0 {
                    visited_policy += c.prior as f64;
                }
            }
            let fpu = parent_q - (cfg.fpu_reduction as f64) * visited_policy.clamp(0.0, 1.0).sqrt();
            let cpuct_dyn =
                (cfg.cpuct as f64) + 1.25 * ((1.0 + parent_visits + 4096.0) / 4096.0).ln();

            let mut best_child = start;
            let mut best_score = f64::NEG_INFINITY;

            for c_idx in start..end {
                let child = &self.nodes[c_idx];
                let eff_visits = (child.visits + child.virtual_loss) as f64;
                let q = if eff_visits == 0.0 {
                    fpu
                } else {
                    (child.value_sum - (child.virtual_loss as f64) * (cfg.virtual_loss as f64))
                        / eff_visits
                };
                let u = cpuct_dyn * (child.prior as f64) * (sqrt_parent / (1.0 + eff_visits));
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_child = c_idx;
                }
            }

            self.nodes[best_child].virtual_loss += 1;
            if let Some(mv) = self.nodes[best_child].mv {
                pos.make_move(mv);
            }
            path.push(best_child);
            cur_idx = best_child;
        }
    }

    fn remove_virtual_loss(&mut self, path: &[usize]) {
        for &idx in path.iter().skip(1) {
            self.nodes[idx].virtual_loss = self.nodes[idx].virtual_loss.saturating_sub(1);
        }
    }

    /// Expands `node_idx` and returns the node's value from its **parent's** perspective (`[-1, 1]`).
    fn expand_node(
        &mut self,
        node_idx: usize,
        pos: &Position,
        policy_logits: &[f32],
        wdl: [f32; 3],
        cfg: &SearchConfig,
        syzygy: Option<&SyzygyTables>,
    ) -> f32 {
        if node_idx != 0 && pos.repetition_count() >= 2 {
            let draw_val_for_node = -(self.signed_contempt(cfg, pos.side_to_move()).clamp(-0.5, 0.5));
            let parent_val = -draw_val_for_node;
            self.nodes[node_idx].state = NodeState::Terminal(parent_val, [0.0, 1.0, 0.0]);
            return parent_val;
        }

        if pos.is_rule_draw() {
            let draw_val_for_node = -(self.signed_contempt(cfg, pos.side_to_move()).clamp(-0.5, 0.5));
            let parent_val = -draw_val_for_node;
            self.nodes[node_idx].state = NodeState::Terminal(parent_val, [0.0, 1.0, 0.0]);
            return parent_val;
        }

        if node_idx != 0 {
            if let Some(tb) = syzygy {
                if let Some(outcome) = tb.probe_wdl(&pos.board) {
                    let (parent_val, node_wdl) = match outcome {
                        TbOutcome::Win => (-1.0f32, [1.0, 0.0, 0.0]),
                        TbOutcome::Loss => (1.0f32, [0.0, 0.0, 1.0]),
                        TbOutcome::Draw => {
                            let draw_val_for_node =
                                -(self.signed_contempt(cfg, pos.side_to_move()).clamp(-0.5, 0.5));
                            (-draw_val_for_node, [0.0, 1.0, 0.0])
                        }
                    };
                    self.nodes[node_idx].state = NodeState::Terminal(parent_val, node_wdl);
                    return parent_val;
                }
            }
        }

        let stm = pos.side_to_move();
        let opp_king = pos.board.king(!stm);
        let children_start = self.nodes.len();
        let mut max_logit = f32::NEG_INFINITY;
        let mut has_immediate_mate = false;
        let mut policy_indices_buf: Vec<u16> = Vec::with_capacity(48);

        pos.board.generate_moves(|piece_moves| {
            for mv in piece_moves {
                let is_castle = pos.is_castle_move(mv);
                let p_idx = move_to_policy_index(mv, stm, is_castle);
                let mut logit = policy_logits.get(p_idx).copied().unwrap_or(-10.0);
                let mut is_immediate_mate = false;
                if gives_check_candidate(&pos.board, mv, opp_king) {
                    let mut next = pos.board.clone();
                    next.play_unchecked(mv);
                    if !next.checkers().is_empty() {
                        if next.status() == GameStatus::Won {
                            is_immediate_mate = true;
                            has_immediate_mate = true;
                        } else {
                            logit += 0.22;
                        }
                    }
                }
                if !is_immediate_mate && pos.board.piece_on(mv.to).is_some() {
                    let see = see_cp(&pos.board, mv);
                    if see >= 150 {
                        logit += 0.25;
                    } else if see >= 50 {
                        logit += 0.12;
                    }
                }
                if logit > max_logit {
                    max_logit = logit;
                }
                let mut child_node = Node::new(Some(mv), is_castle, logit);
                if is_immediate_mate {
                    child_node.state = NodeState::Terminal(1.0, [0.0, 0.0, 1.0]);
                }
                policy_indices_buf.push(p_idx as u16);
                self.nodes.push(child_node);
            }
            false
        });

        let children_len = self.nodes.len() - children_start;
        if children_len == 0 {
            if !pos.board.checkers().is_empty() {
                self.nodes[node_idx].state = NodeState::Terminal(1.0, [0.0, 0.0, 1.0]);
                return 1.0;
            }
            let draw_val_for_node =
                -(self.signed_contempt(cfg, pos.side_to_move()).clamp(-0.5, 0.5));
            let parent_val = -draw_val_for_node;
            self.nodes[node_idx].state = NodeState::Terminal(parent_val, [0.0, 1.0, 0.0]);
            return parent_val;
        }

        const POLICY_INV_TEMP: f32 = 1.0 / 1.18;
        let mut sum_exp = 0.0f32;
        for child in &mut self.nodes[children_start..children_start + children_len] {
            let e = ((child.prior - max_logit) * POLICY_INV_TEMP).exp();
            child.prior = e;
            sum_exp += e;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 1.0 };
        for child in &mut self.nodes[children_start..children_start + children_len] {
            child.prior *= inv_sum;
            if matches!(child.state, NodeState::Terminal(_, _)) {
                child.prior = child.prior.max(0.95);
            }
        }

        self.nodes[node_idx].children_start = children_start;
        self.nodes[node_idx].children_len = children_len;
        if node_idx != 0 && has_immediate_mate {
            self.nodes[node_idx].state = NodeState::Terminal(-1.0, [1.0, 0.0, 0.0]);
            return -1.0;
        }
        self.nodes[node_idx].state = NodeState::Expanded;

        if pos.repetition_count() == 0
            && pos.board.halfmove_clock() < 60
            && self.tt_priors.len() + children_len <= TT_PRIORS_CAP
        {
            let h = pos.board.hash();
            let offset = self.tt_priors.len() as u32;
            for (k, &p_idx) in policy_indices_buf.iter().enumerate() {
                self.tt_priors.push((p_idx, self.nodes[children_start + k].prior));
            }
            self.tt[(h as usize) & TT_MASK] = TtSlot {
                hash: h,
                wdl,
                offset,
                len: children_len as u16,
                gen_tag: self.tt_gen,
            };
        }

        let c = self.signed_contempt(cfg, pos.side_to_move());
        let mut node_val = (wdl[0] - wdl[2]) - c * wdl[1];
        if cfg.endgame_shaping && (pos.board.occupied().len() <= 14 || pos.board.halfmove_clock() >= 24) {
            node_val = apply_endgame_shaping(&pos.board, node_val);
        }
        -node_val
    }

    fn expand_from_cache(
        &mut self,
        node_idx: usize,
        pos: &Position,
        slot: TtSlot,
        cfg: &SearchConfig,
    ) -> f32 {
        let stm = pos.side_to_move();
        let opp_king = pos.board.king(!stm);
        let children_start = self.nodes.len();
        let cached_slice = &self.tt_priors[slot.offset as usize..slot.offset as usize + slot.len as usize];
        self.nodes.reserve(cached_slice.len());

        let mut idx_in_slice = 0usize;
        pos.board.generate_moves(|piece_moves| {
            for mv in piece_moves {
                let is_castle = pos.is_castle_move(mv);
                let p_idx = move_to_policy_index(mv, stm, is_castle) as u16;
                let prior = if idx_in_slice < cached_slice.len() && cached_slice[idx_in_slice].0 == p_idx {
                    cached_slice[idx_in_slice].1
                } else {
                    cached_slice
                        .iter()
                        .find(|&&(ci, _)| ci == p_idx)
                        .map(|&(_, pr)| pr)
                        .unwrap_or(0.01)
                };
                idx_in_slice += 1;
                let mut child = Node::new(Some(mv), is_castle, prior);
                if gives_check_candidate(&pos.board, mv, opp_king) {
                    let mut next = pos.board.clone();
                    next.play_unchecked(mv);
                    if !next.checkers().is_empty() && next.status() == GameStatus::Won {
                        child.state = NodeState::Terminal(1.0, [0.0, 0.0, 1.0]);
                    }
                }
                self.nodes.push(child);
            }
            false
        });

        let children_len = self.nodes.len() - children_start;
        self.nodes[node_idx].children_start = children_start;
        self.nodes[node_idx].children_len = children_len;
        self.nodes[node_idx].state = NodeState::Expanded;

        let wdl = slot.wdl;
        let c = self.signed_contempt(cfg, pos.side_to_move());
        let mut node_val = (wdl[0] - wdl[2]) - c * wdl[1];
        if cfg.endgame_shaping && (pos.board.occupied().len() <= 14 || pos.board.halfmove_clock() >= 24) {
            node_val = apply_endgame_shaping(&pos.board, node_val);
        }
        -node_val
    }

    fn backup_path(
        &mut self,
        path: &[usize],
        leaf_val_parent: f32,
        leaf_wdl_node: [f32; 3],
        clear_virtual_loss: bool,
    ) {
        let mut val = leaf_val_parent as f64;
        let mut wdl = [
            leaf_wdl_node[0] as f64,
            leaf_wdl_node[1] as f64,
            leaf_wdl_node[2] as f64,
        ];

        let root_start = self.nodes[0].children_start;
        for &idx in path.iter().rev() {
            let node = &mut self.nodes[idx];
            if clear_virtual_loss && idx != 0 {
                node.virtual_loss = node.virtual_loss.saturating_sub(1);
            }
            node.visits += 1;
            node.value_sum += val;

            if path.len() >= 2 && idx == path[1] {
                let rel = idx.saturating_sub(root_start);
                if rel < self.root_wdl.len() {
                    self.root_wdl[rel][0] += wdl[0];
                    self.root_wdl[rel][1] += wdl[1];
                    self.root_wdl[rel][2] += wdl[2];
                }
            }

            val = if val.abs() >= 0.99 {
                // Keep forced mate ordering (faster mate > slower mate) strictly above non-mate evals.
                -(val - val.signum() * 0.0003)
            } else {
                -val
            };
            wdl = [wdl[2], wdl[1], wdl[0]];
        }
    }

    fn should_stop_early_lcb(&self) -> bool {
        let root = &self.nodes[0];
        if root.children_len < 2 {
            return true;
        }
        let start = root.children_start;
        let end = start + root.children_len;
        let mut best_idx = start;
        let mut best_v = 0u32;
        let mut second_idx = start;
        let mut second_v = 0u32;

        for idx in start..end {
            let n = &self.nodes[idx];
            if matches!(n.state, NodeState::Terminal(v, _) if v >= 0.99) {
                return true;
            }
            if n.visits > best_v {
                second_v = best_v;
                second_idx = best_idx;
                best_v = n.visits;
                best_idx = idx;
            } else if n.visits > second_v {
                second_v = n.visits;
                second_idx = idx;
            }
        }
        if best_v < 64 || second_v == 0 || best_v < second_v.saturating_mul(3) {
            return false;
        }
        let best = &self.nodes[best_idx];
        let second = &self.nodes[second_idx];
        let lcb_best = best.q_parent() - 0.18 / (best_v as f64).sqrt();
        let ucb_second = second.q_parent() + 0.18 / (second_v as f64).sqrt();
        lcb_best > ucb_second + 0.14
    }

    fn build_result(
        &self,
        cfg: &SearchConfig,
        allow_temp: bool,
        total_nodes: u64,
        elapsed_ms: u64,
        nps: u64,
        seldepth: usize,
    ) -> SearchResult {
        let root = &self.nodes[0];
        let start = root.children_start;
        let end = start + root.children_len;
        let mut children: Vec<usize> = (start..end).collect();
        let lcb_score = |idx: usize| -> f64 {
            let n = &self.nodes[idx];
            if matches!(n.state, NodeState::Terminal(v, _) if v >= 0.99) {
                100.0
            } else if n.visits == 0 {
                -10.0 + n.prior as f64
            } else {
                n.q_parent() - 0.18 / (n.visits as f64).sqrt()
            }
        };
        children.sort_by(|&a, &b| {
            lcb_score(b)
                .partial_cmp(&lcb_score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| self.nodes[b].visits.cmp(&self.nodes[a].visits))
        });

        let multipv = cfg.multipv.max(1).min(children.len().max(1));
        let mut lines = Vec::with_capacity(multipv);

        for (rank, &c_idx) in children.iter().take(multipv).enumerate() {
            let child = &self.nodes[c_idx];
            let q = child.q_parent();
            let cp = q_to_cp(q);
            let wdl_mille = if child.visits > 0 {
                let rel = c_idx.saturating_sub(start);
                if rel < self.root_wdl.len() {
                    let v = child.visits as f64;
                    let w = ((self.root_wdl[rel][2] / v) * 1000.0).round() as u32;
                    let d = ((self.root_wdl[rel][1] / v) * 1000.0).round() as u32;
                    let l = 1000u32.saturating_sub(w + d);
                    [w, d, l]
                } else {
                    [333, 334, 333]
                }
            } else {
                [333, 334, 333]
            };

            let pv_moves = self.extract_pv(c_idx, 12);
            lines.push(PvLine {
                multipv: rank + 1,
                visits: child.visits,
                cp,
                wdl_mille,
                moves: pv_moves,
            });
        }

        let chosen_idx = if allow_temp && children.len() > 1 {
            let best_q = self.nodes[children[0]].q_parent();
            let temp = cfg.opening_temp.clamp(0.1, 2.0) as f64;
            let mut weights: Vec<(usize, f64)> = Vec::new();
            let mut total_w = 0.0;
            for &c_idx in children.iter().take(4) {
                let c = &self.nodes[c_idx];
                if c.visits > 0 && c.q_parent() >= best_q - 0.10 {
                    let w = (c.visits as f64).powf(0.45 / temp.max(0.5));
                    total_w += w;
                    weights.push((c_idx, w));
                }
            }
            if weights.len() > 1 && total_w > 0.0 {
                let mut r = rand::thread_rng().gen_range(0.0..total_w);
                let mut picked = children[0];
                for (c_idx, w) in weights {
                    if r <= w {
                        picked = c_idx;
                        break;
                    }
                    r -= w;
                }
                Some(picked)
            } else {
                children.first().copied()
            }
        } else {
            children.first().copied()
        };

        let best_node = chosen_idx.map(|idx| &self.nodes[idx]);
        let best_move = best_node.and_then(|n| n.mv);
        let best_move_uci = best_node
            .and_then(|n| n.mv.map(|m| move_to_uci(m, n.is_castle)))
            .unwrap_or_else(|| "0000".to_string());
        let ponder_uci = chosen_idx
            .and_then(|idx| self.extract_pv(idx, 2).get(1).cloned());

        SearchResult {
            best_move,
            best_move_uci,
            ponder_uci,
            total_nodes,
            elapsed_ms,
            nps,
            seldepth,
            lines,
        }
    }

    fn extract_pv(&self, start_child_idx: usize, max_len: usize) -> Vec<String> {
        let mut pv = Vec::with_capacity(max_len);
        let mut cur = start_child_idx;

        for _ in 0..max_len {
            let node = &self.nodes[cur];
            if let Some(mv) = node.mv {
                pv.push(move_to_uci(mv, node.is_castle));
            } else {
                break;
            }
            if node.children_len == 0 {
                break;
            }
            let s = node.children_start;
            let e = s + node.children_len;
            let next = (s..e).max_by_key(|&i| self.nodes[i].visits);
            match next {
                Some(n_idx) if self.nodes[n_idx].visits > 0 => cur = n_idx,
                _ => break,
            }
        }
        pv
    }
}

#[inline]
pub fn q_to_cp(q: f64) -> i32 {
    let clamped = q.clamp(-0.995, 0.995);
    let win_prob = 0.5 * (clamped + 1.0);
    let cp = 350.0 * (win_prob / (1.0 - win_prob)).ln();
    cp.round().clamp(-30000.0, 30000.0) as i32
}

/// Applies lightweight material tie-breaking, endgame mop-up (pushing lone king
/// toward the edge/corner), and 50-move clock decay to break winning loops.
#[inline]
fn apply_endgame_shaping(board: &cozy_chess::Board, raw_val: f32) -> f32 {
    use cozy_chess::{Color, Piece};

    let stm = board.side_to_move();
    let opp = !stm;

    let piece_cp = |c: Color| -> i32 {
        let bb = board.colors(c);
        (board.pieces(Piece::Pawn) & bb).len() as i32 * 100
            + (board.pieces(Piece::Knight) & bb).len() as i32 * 300
            + (board.pieces(Piece::Bishop) & bb).len() as i32 * 320
            + (board.pieces(Piece::Rook) & bb).len() as i32 * 500
            + (board.pieces(Piece::Queen) & bb).len() as i32 * 900
    };

    let mat_diff = piece_cp(stm) - piece_cp(opp);
    // Soft-compress saturated evaluations (> 0.82) so material/mop-up shaping stays
    // meaningful in winning positions while remaining strictly below forced checkmates.
    let base = if raw_val.abs() > 0.82 {
        raw_val.signum() * (0.82 + (raw_val.abs() - 0.82) * 0.35)
    } else {
        raw_val
    };
    let mut val = base + 0.035 * (mat_diff as f32 / 900.0).clamp(-2.2, 2.2);

    if mat_diff.abs() >= 400 {
        let (win_c, lose_c, sign) = if mat_diff > 0 {
            (stm, opp, 1.0f32)
        } else {
            (opp, stm, -1.0f32)
        };
        let lose_non_king = (board.colors(lose_c) & !board.pieces(Piece::King)).len();
        if lose_non_king <= 3 {
            let wk = board.king(win_c);
            let lk = board.king(lose_c);
            let df = (lk.file() as i32 as f32 - 3.5).abs();
            let dr = (lk.rank() as i32 as f32 - 3.5).abs();
            let edge = df.max(dr) / 3.5;
            let corner = (df + dr) / 7.0;
            let k_dist = ((wk.file() as i32 - lk.file() as i32).abs()
                + (wk.rank() as i32 - lk.rank() as i32).abs()) as f32;
            let close = (14.0 - k_dist) / 14.0;
            val += sign * 0.055 * (0.60 * (0.5 * edge + 0.5 * corner) + 0.40 * close);

            // Reward advancing passed/winning pawns toward promotion to convert faster.
            let win_pawns = board.pieces(Piece::Pawn) & board.colors(win_c);
            if !win_pawns.is_empty() {
                let mut pawn_push = 0.0f32;
                for sq in win_pawns {
                    let adv = if win_c == Color::White {
                        sq.rank() as i32
                    } else {
                        7 - (sq.rank() as i32)
                    };
                    let t = (adv as f32 / 6.0).clamp(0.0, 1.0);
                    pawn_push += t * t;
                }
                val += sign * 0.035 * pawn_push.min(1.5);
            }
        }
    }

    let hm = board.halfmove_clock();
    let hm_start = if mat_diff.abs() >= 400 { 24 } else { 40 };
    if hm >= hm_start {
        let decay = 1.0 - ((hm - hm_start) as f32 / 75.0).clamp(0.0, 0.85);
        val *= decay;
    }

    val.clamp(-0.975, 0.975)
}

#[inline]
fn see_piece_val(piece: Piece) -> i32 {
    match piece {
        Piece::Pawn => 100,
        Piece::Knight => 300,
        Piece::Bishop => 320,
        Piece::Rook => 500,
        Piece::Queen => 900,
        Piece::King => 20000,
    }
}

#[inline]
fn least_valuable_attacker(
    board: &cozy_chess::Board,
    side: Color,
    sq: Square,
    occ: BitBoard,
) -> Option<(Square, Piece)> {
    let side_bb = board.colors(side) & occ;
    let pawns = side_bb & board.pieces(Piece::Pawn) & get_pawn_attacks(sq, !side);
    if let Some(from) = pawns.next_square() {
        return Some((from, Piece::Pawn));
    }
    let knights = side_bb & board.pieces(Piece::Knight) & get_knight_moves(sq);
    if let Some(from) = knights.next_square() {
        return Some((from, Piece::Knight));
    }
    let diag = get_bishop_moves(sq, occ);
    let bishops = side_bb & board.pieces(Piece::Bishop) & diag;
    if let Some(from) = bishops.next_square() {
        return Some((from, Piece::Bishop));
    }
    let ortho = get_rook_moves(sq, occ);
    let rooks = side_bb & board.pieces(Piece::Rook) & ortho;
    if let Some(from) = rooks.next_square() {
        return Some((from, Piece::Rook));
    }
    let queens = side_bb & board.pieces(Piece::Queen) & (diag | ortho);
    if let Some(from) = queens.next_square() {
        return Some((from, Piece::Queen));
    }
    let kings = side_bb & board.pieces(Piece::King) & get_king_moves(sq);
    if let Some(from) = kings.next_square() {
        return Some((from, Piece::King));
    }
    None
}

/// Fast Static Exchange Evaluation (centipawns) for a capture move.
fn see_cp(board: &cozy_chess::Board, mv: Move) -> i32 {
    let Some(captured) = board.piece_on(mv.to) else {
        return 0;
    };
    let Some(mut attacker) = board.piece_on(mv.from) else {
        return 0;
    };

    let mut gain = [0i32; 32];
    let mut d = 0usize;
    gain[0] = see_piece_val(captured);
    if let Some(promo) = mv.promotion {
        gain[0] += see_piece_val(promo) - 100;
        attacker = promo;
    }

    let mut occ = board.occupied() ^ mv.from.bitboard();
    let mut side = !board.side_to_move();

    loop {
        d += 1;
        if d >= 31 {
            break;
        }
        gain[d] = see_piece_val(attacker) - gain[d - 1];
        if (-gain[d - 1]).max(gain[d]) < 0 {
            break;
        }
        let Some((from_sq, next_piece)) = least_valuable_attacker(board, side, mv.to, occ) else {
            break;
        };
        occ ^= from_sq.bitboard();
        attacker = next_piece;
        side = !side;
    }

    while d > 1 {
        d -= 1;
        gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
    }
    gain[0]
}
