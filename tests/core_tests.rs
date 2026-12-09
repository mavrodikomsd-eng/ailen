use std::sync::atomic::AtomicBool;

use ailen::eval::{Evaluator, HeuristicEvaluator, OnnxEvaluator};
use ailen::mcts::{MctsEngine, SearchConfig, SearchLimits};
use ailen::move_map::{move_to_policy_index, move_to_uci, POLICY_SIZE};
use ailen::polyglot::{polyglot_hash, PolyglotBook};
use ailen::position::{Position, TENSOR_SIZE};

#[test]
fn polyglot_startpos_hash_matches_spec() {
    let pos = Position::startpos();
    assert_eq!(polyglot_hash(&pos), 0x463b_9618_1691_fc9c);
}

#[test]
fn polyglot_e4_hash_matches_spec() {
    let mut pos = Position::startpos();
    let mv = pos.parse_uci_move("e2e4").expect("e2e4 should be legal");
    pos.make_move(mv);
    assert_eq!(polyglot_hash(&pos), 0x823c_9b50_fd11_4196);
}

#[test]
fn uci_castling_roundtrip_works() {
    let pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let oo = pos.parse_uci_move("e1g1").expect("white O-O legal");
    assert!(pos.is_castle_move(oo));
    assert_eq!(move_to_uci(oo, true), "e1g1");

    let ooo = pos.parse_uci_move("e1c1").expect("white O-O-O legal");
    assert!(pos.is_castle_move(ooo));
    assert_eq!(move_to_uci(ooo, true), "e1c1");
}

#[test]
fn policy_indices_are_in_bounds_and_unique_for_startpos() {
    let pos = Position::startpos();
    let mut seen = std::collections::HashSet::new();
    for mv in pos.legal_moves() {
        let idx = move_to_policy_index(mv, pos.side_to_move(), pos.is_castle_move(mv));
        assert!(idx < POLICY_SIZE);
        assert!(seen.insert(idx), "duplicate policy index {idx}");
    }
    assert_eq!(seen.len(), 20);
}

#[test]
fn tensor_encoding_flips_perspective_for_black() {
    let mut pos = Position::startpos();
    let mut planes = [0.0f32; TENSOR_SIZE];
    pos.to_planes(&mut planes);
    // White pawn at e2 (sq 12) -> plane 0, index 12 == 1.0
    assert_eq!(planes[12], 1.0);

    let mv = pos.parse_uci_move("e2e4").unwrap();
    pos.make_move(mv);
    pos.to_planes(&mut planes);
    // Now it's Black's turn: Black's pawn at e7 (sq 52) flipped -> sq 12 in oriented coords
    assert_eq!(planes[12], 1.0);
    // Constant plane 19 is all 1.0
    assert_eq!(planes[19 * 64], 1.0);
}

#[test]
fn mcts_finds_mate_in_one() {
    // Scholar's mate setup: Qxf7#
    let pos = Position::from_fen(
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    )
    .unwrap();
    let mut engine = MctsEngine::new();
    let eval = HeuristicEvaluator;
    let cfg = SearchConfig {
        batch_size: 16,
        multipv: 2,
        ..Default::default()
    };
    let limits = SearchLimits {
        max_nodes: Some(200),
        ..Default::default()
    };
    let stop = AtomicBool::new(false);

    let res = engine.search(&pos, &eval, &cfg, &limits, &stop);
    assert_eq!(res.best_move_uci, "h5f7");
    assert!(!res.lines.is_empty());
}

#[test]
fn polyglot_book_probe_reads_entry() {
    let mut tmp = std::env::temp_dir();
    tmp.push("ailen_test_book.bin");

    let pos = Position::startpos();
    let key = polyglot_hash(&pos);
    // e2e4 in polyglot: from=e2 (file=4, rank=1), to=e4 (file=4, rank=3)
    let raw_move: u16 = (1 << 9) | (4 << 6) | (3 << 3) | 4;
    let mut entry = Vec::with_capacity(16);
    entry.extend_from_slice(&key.to_be_bytes());
    entry.extend_from_slice(&raw_move.to_be_bytes());
    entry.extend_from_slice(&100u16.to_be_bytes());
    entry.extend_from_slice(&0u32.to_be_bytes());
    std::fs::write(&tmp, &entry).unwrap();

    let book = PolyglotBook::load(&tmp).unwrap();
    let mv = book.probe_move(&pos).expect("book should return e2e4");
    assert_eq!(move_to_uci(mv, false), "e2e4");

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn onnx_evaluator_runs_batched_inference_and_mcts() {
    let model_path = std::path::Path::new("weights/ailen-tiny-test.onnx");
    if !model_path.exists() {
        return;
    }

    let ev = OnnxEvaluator::load(model_path, true).expect("load test onnx model");
    let pos1 = Position::startpos();
    let mut pos2 = Position::startpos();
    let mv = pos2.parse_uci_move("e2e4").unwrap();
    pos2.make_move(mv);

    let batch_out = ev.evaluate_batch(&[&pos1, &pos2]);
    assert_eq!(batch_out.len(), 2);
    assert_eq!(batch_out[0].policy_logits.len(), POLICY_SIZE);
    let wdl_sum: f32 = batch_out[0].wdl.iter().sum();
    assert!((wdl_sum - 1.0).abs() < 1e-3, "wdl_sum={wdl_sum}");

    let mut engine = MctsEngine::new();
    let cfg = SearchConfig {
        batch_size: 16,
        multipv: 2,
        ..Default::default()
    };
    let limits = SearchLimits {
        max_nodes: Some(64),
        ..Default::default()
    };
    let stop = AtomicBool::new(false);
    let res = engine.search(&pos1, &ev, &cfg, &limits, &stop);
    assert_ne!(res.best_move_uci, "0000");
    assert_eq!(res.lines.len(), 2);
}

#[test]
fn mcts_prefers_mate_in_one_over_queen_blunder() {
    // Position with multiple queens where mate in 1 is available (Qb2#/Qa1# etc.)
    let pos = Position::from_fen("2K5/8/1q6/q7/8/8/8/3k4 b - - 0 1").unwrap();
    let mut engine = MctsEngine::new();
    let eval = HeuristicEvaluator;
    let cfg = SearchConfig {
        batch_size: 128,
        ..Default::default()
    };
    let limits = SearchLimits {
        max_nodes: Some(256),
        ..Default::default()
    };
    let stop = AtomicBool::new(false);

    let res = engine.search(&pos, &eval, &cfg, &limits, &stop);
    // Verify the chosen move actually delivers checkmate or wins without blundering
    let mv = pos.parse_uci_move(&res.best_move_uci).unwrap();
    let mut next = pos.clone();
    next.make_move(mv);
    assert_eq!(
        next.board.status(),
        cozy_chess::GameStatus::Won,
        "Expected immediate mate, got {}",
        res.best_move_uci
    );
}

#[test]
fn syzygy_probes_known_endgame_when_present() {
    let dir = std::path::Path::new("syzygy");
    if !dir.is_dir() {
        return;
    }
    let (tb, files) = ailen::syzygy::SyzygyTables::load(dir).expect("load syzygy");
    assert!(files >= 100);
    assert!(tb.max_pieces() >= 5);

    // K+Q vs K (White winning)
    let pos_win = Position::from_fen("8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1").unwrap();
    assert_eq!(tb.probe_wdl(&pos_win.board), Some(ailen::syzygy::TbOutcome::Win));
    let (mv, outcome) = tb.best_move(&pos_win.board).expect("best move");
    assert_ne!(mv, "0000");
    assert_eq!(outcome, ailen::syzygy::TbOutcome::Win);
}
