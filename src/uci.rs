use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use cozy_chess::Color;

use crate::eval::{Evaluator, HeuristicEvaluator, OnnxEvaluator};
use crate::mcts::{MctsEngine, SearchConfig, SearchLimits};
use crate::move_map::move_to_uci;
use crate::polyglot::PolyglotBook;
use crate::position::Position;
use crate::syzygy::{SyzygyTables, TbOutcome};

pub struct UciState {
    pub pos: Position,
    pub cfg: SearchConfig,
    pub use_book: bool,
    pub book: Option<PolyglotBook>,
    pub book_path: String,
    pub weights_file: String,
    pub use_cuda: bool,
    pub syzygy: Option<Arc<SyzygyTables>>,
    pub syzygy_path: String,
    pub evaluator: Arc<dyn Evaluator>,
}

impl Default for UciState {
    fn default() -> Self {
        let (syzygy, syzygy_path) = if std::path::Path::new("syzygy").is_dir() {
            match SyzygyTables::load("syzygy") {
                Ok((tb, _)) => (Some(Arc::new(tb)), "syzygy".to_string()),
                Err(_) => (None, String::new()),
            }
        } else {
            (None, String::new())
        };
        Self {
            pos: Position::startpos(),
            cfg: SearchConfig::default(),
            use_book: true,
            book: None,
            book_path: String::new(),
            weights_file: String::new(),
            use_cuda: true,
            syzygy,
            syzygy_path,
            evaluator: Arc::new(HeuristicEvaluator),
        }
    }
}

fn finish_search(
    active: &mut Option<JoinHandle<MctsEngine>>,
    stop_flag: &AtomicBool,
    search_gen: &AtomicU64,
    engine_slot: &mut Option<MctsEngine>,
) {
    if let Some(handle) = active.take() {
        search_gen.fetch_add(1, Ordering::Relaxed);
        stop_flag.store(true, Ordering::Relaxed);
        if let Ok(eng) = handle.join() {
            *engine_slot = Some(eng);
        }
    }
}

pub fn run_uci_loop() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut state = UciState::default();
    let mut engine_slot = Some(MctsEngine::new());
    let mut active_search: Option<JoinHandle<MctsEngine>> = None;
    let stop_flag = Arc::new(AtomicBool::new(false));
    let search_gen = Arc::new(AtomicU64::new(0));
    let mut pending_ponder_ms: Option<u64> = None;

    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let cmd = raw.trim();
        if cmd.is_empty() {
            continue;
        }

        let tokens: Vec<&str> = cmd.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                writeln!(stdout, "id name Ailen 0.1.0").ok();
                writeln!(stdout, "id author Ailen Project").ok();
                writeln!(
                    stdout,
                    "option name BatchSize type spin default 64 min 1 max 512"
                )
                .ok();
                writeln!(
                    stdout,
                    "option name MultiPV type spin default 1 min 1 max 16"
                )
                .ok();
                writeln!(
                    stdout,
                    "option name Contempt type spin default 0 min -50 max 50"
                )
                .ok();
                writeln!(stdout, "option name Ponder type check default false").ok();
                writeln!(
                    stdout,
                    "option name UseBook type check default true"
                )
                .ok();
                writeln!(
                    stdout,
                    "option name BookPath type string default <empty>"
                )
                .ok();
                writeln!(
                    stdout,
                    "option name WeightsFile type string default <empty>"
                )
                .ok();
                writeln!(
                    stdout,
                    "option name UseCUDA type check default true"
                )
                .ok();
                writeln!(
                    stdout,
                    "option name OpeningTemp type spin default 0 min 0 max 200"
                )
                .ok();
                writeln!(
                    stdout,
                    "option name SyzygyPath type string default <empty>"
                )
                .ok();
                writeln!(
                    stdout,
                    "option name EndgameShaping type check default true"
                )
                .ok();
                writeln!(stdout, "uciok").ok();
                stdout.flush().ok();
            }
            "isready" => {
                writeln!(stdout, "readyok").ok();
                stdout.flush().ok();
            }
            "ucinewgame" => {
                finish_search(&mut active_search, &stop_flag, &search_gen, &mut engine_slot);
                pending_ponder_ms = None;
                state.pos = Position::startpos();
                if let Some(eng) = engine_slot.as_mut() {
                    eng.clear();
                }
            }
            "position" => {
                finish_search(&mut active_search, &stop_flag, &search_gen, &mut engine_slot);
                parse_position(&mut state.pos, &tokens[1..]);
            }
            "setoption" => {
                finish_search(&mut active_search, &stop_flag, &search_gen, &mut engine_slot);
                handle_setoption(&mut state, &tokens[1..]);
            }
            "go" => {
                finish_search(&mut active_search, &stop_flag, &search_gen, &mut engine_slot);
                let is_ponder = tokens[1..].contains(&"ponder");

                if !is_ponder && state.use_book {
                    if let Some(book) = &state.book {
                        if let Some(book_mv) = book.probe_move(&state.pos) {
                            let is_castle = state.pos.is_castle_move(book_mv);
                            let uci_str = move_to_uci(book_mv, is_castle);
                            writeln!(stdout, "info string book move {uci_str}").ok();
                            writeln!(stdout, "bestmove {uci_str}").ok();
                            stdout.flush().ok();
                            continue;
                        }
                    }
                }

                if !is_ponder {
                    if let Some(tb) = &state.syzygy {
                        if let Some((tb_move, outcome)) = tb.best_move(&state.pos.board) {
                            let (cp, wdl) = match outcome {
                                TbOutcome::Win => (20000, [1000, 0, 0]),
                                TbOutcome::Draw => (0, [0, 1000, 0]),
                                TbOutcome::Loss => (-20000, [0, 0, 1000]),
                            };
                            writeln!(
                                stdout,
                                "info depth 1 seldepth 1 multipv 1 score cp {cp} wdl {} {} {} nodes 1 nps 1000 time 1 pv {tb_move}",
                                wdl[0], wdl[1], wdl[2]
                            )
                            .ok();
                            writeln!(stdout, "bestmove {tb_move}").ok();
                            stdout.flush().ok();
                            continue;
                        }
                    }
                }

                let mut limits = parse_go_limits(
                    &tokens[1..],
                    state.pos.side_to_move(),
                    state.pos.board.fullmove_number(),
                );
                if is_ponder {
                    pending_ponder_ms = limits.max_time_ms;
                    limits.max_time_ms = None;
                    limits.max_nodes = None;
                } else {
                    pending_ponder_ms = None;
                }

                let mut eng = engine_slot.take().unwrap_or_else(MctsEngine::new);
                let pos = state.pos.clone();
                let evaluator = Arc::clone(&state.evaluator);
                let cfg = state.cfg.clone();
                let syzygy = state.syzygy.clone();
                let sf = Arc::clone(&stop_flag);
                sf.store(false, Ordering::Relaxed);
                let my_gen = search_gen.fetch_add(1, Ordering::Relaxed) + 1;

                active_search = Some(std::thread::spawn(move || {
                    let result = eng.search_with_syzygy(
                        &pos,
                        evaluator.as_ref(),
                        &cfg,
                        &limits,
                        &sf,
                        syzygy.as_deref(),
                    );
                    let mut out = io::stdout().lock();
                    for line in &result.lines {
                        let pv_str = line.moves.join(" ");
                        writeln!(
                            out,
                            "info depth {} seldepth {} multipv {} score cp {} wdl {} {} {} nodes {} nps {} time {} pv {}",
                            result.seldepth.max(1),
                            result.seldepth.max(1),
                            line.multipv,
                            line.cp,
                            line.wdl_mille[0],
                            line.wdl_mille[1],
                            line.wdl_mille[2],
                            result.total_nodes,
                            result.nps,
                            result.elapsed_ms,
                            pv_str
                        )
                        .ok();
                    }
                    if let Some(ponder) = &result.ponder_uci {
                        writeln!(out, "bestmove {} ponder {ponder}", result.best_move_uci).ok();
                    } else {
                        writeln!(out, "bestmove {}", result.best_move_uci).ok();
                    }
                    out.flush().ok();
                    let _ = my_gen;
                    eng
                }));
            }
            "ponderhit" => {
                if let Some(ms) = pending_ponder_ms.take() {
                    let sf = Arc::clone(&stop_flag);
                    let gen_ref = Arc::clone(&search_gen);
                    let target_gen = gen_ref.load(Ordering::Relaxed);
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(ms));
                        if gen_ref.load(Ordering::Relaxed) == target_gen {
                            sf.store(true, Ordering::Relaxed);
                        }
                    });
                }
            }
            "d" => {
                writeln!(stdout, "{}", state.pos.board).ok();
                stdout.flush().ok();
            }
            "stop" => {
                finish_search(&mut active_search, &stop_flag, &search_gen, &mut engine_slot);
            }
            "quit" => {
                finish_search(&mut active_search, &stop_flag, &search_gen, &mut engine_slot);
                break;
            }
            _ => {}
        }
    }
    finish_search(&mut active_search, &stop_flag, &search_gen, &mut engine_slot);
}

fn parse_position(pos: &mut Position, args: &[&str]) {
    if args.is_empty() {
        return;
    }

    let mut idx = 0usize;
    if args[0] == "startpos" {
        *pos = Position::startpos();
        idx = 1;
    } else if args[0] == "fen" {
        idx = 1;
        let mut fen_parts = Vec::new();
        while idx < args.len() && args[idx] != "moves" {
            fen_parts.push(args[idx]);
            idx += 1;
        }
        let fen = fen_parts.join(" ");
        if let Ok(parsed) = Position::from_fen(&fen) {
            *pos = parsed;
        }
    }

    if idx < args.len() && args[idx] == "moves" {
        for &mv_str in &args[idx + 1..] {
            if let Some(mv) = pos.parse_uci_move(mv_str) {
                pos.make_move(mv);
            }
        }
    }
}

fn handle_setoption(state: &mut UciState, args: &[&str]) {
    let mut name_parts = Vec::new();
    let mut value_parts = Vec::new();
    let mut in_name = false;
    let mut in_value = false;

    for &tok in args {
        match tok {
            "name" => {
                in_name = true;
                in_value = false;
            }
            "value" => {
                in_name = false;
                in_value = true;
            }
            _ => {
                if in_name {
                    name_parts.push(tok);
                } else if in_value {
                    value_parts.push(tok);
                }
            }
        }
    }

    let name = name_parts.join(" ").to_ascii_lowercase();
    let value = value_parts.join(" ");

    match name.as_str() {
        "batchsize" => {
            if let Ok(v) = value.parse::<usize>() {
                state.cfg.batch_size = v.clamp(1, 512);
            }
        }
        "multipv" => {
            if let Ok(v) = value.parse::<usize>() {
                state.cfg.multipv = v.clamp(1, 16);
            }
        }
        "contempt" => {
            if let Ok(v) = value.parse::<f32>() {
                state.cfg.contempt = (v / 100.0).clamp(-0.5, 0.5);
            }
        }
        "usebook" => {
            if let Ok(v) = value.parse::<bool>() {
                state.use_book = v;
            }
        }
        "bookpath" => {
            state.book_path = value.clone();
            if value.is_empty() || value == "<empty>" {
                state.book = None;
            } else if let Ok(book) = PolyglotBook::load(&value) {
                state.book = Some(book);
            }
        }
        "weightsfile" => {
            state.weights_file = value.clone();
            if value.is_empty() || value == "<empty>" {
                state.evaluator = Arc::new(HeuristicEvaluator);
                println!("info string switched to HeuristicEvaluator");
            } else {
                match OnnxEvaluator::load(&value, state.use_cuda) {
                    Ok(ev) => {
                        println!("info string loaded ONNX model '{value}' (backend: {})", ev.backend);
                        state.evaluator = Arc::new(ev);
                    }
                    Err(err) => {
                        println!("info string failed to load weights: {err}");
                    }
                }
            }
        }
        "usecuda" => {
            if let Ok(v) = value.parse::<bool>() {
                state.use_cuda = v;
                if !state.weights_file.is_empty() && state.weights_file != "<empty>" {
                    if let Ok(ev) = OnnxEvaluator::load(&state.weights_file, state.use_cuda) {
                        println!("info string reloaded ONNX model (backend: {})", ev.backend);
                        state.evaluator = Arc::new(ev);
                    }
                }
            }
        }
        "openingtemp" => {
            if let Ok(v) = value.parse::<f32>() {
                state.cfg.opening_temp = (v / 100.0).clamp(0.0, 2.0);
            }
        }
        "endgameshaping" => {
            state.cfg.endgame_shaping = value.eq_ignore_ascii_case("true");
        }
        "syzygypath" => {
            state.syzygy_path = value.clone();
            if value.is_empty() || value == "<empty>" {
                state.syzygy = None;
                println!("info string Syzygy tablebases disabled");
            } else {
                match SyzygyTables::load(&value) {
                    Ok((tb, files)) => {
                        println!("info string loaded Syzygy ({files} files, up to {} pieces) from '{value}'", tb.max_pieces());
                        state.syzygy = Some(Arc::new(tb));
                    }
                    Err(err) => {
                        println!("info string failed to load Syzygy: {err}");
                    }
                }
            }
        }
        _ => {}
    }
}

fn parse_go_limits(args: &[&str], stm: Color, fullmove: u16) -> SearchLimits {
    let mut limits = SearchLimits::default();
    let mut wtime: Option<u64> = None;
    let mut btime: Option<u64> = None;
    let mut winc: u64 = 0;
    let mut binc: u64 = 0;
    let mut movestogo: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "nodes" => {
                if i + 1 < args.len() {
                    limits.max_nodes = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "movetime" => {
                if i + 1 < args.len() {
                    limits.max_time_ms = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "depth" => {
                if i + 1 < args.len() {
                    limits.max_depth = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "wtime" => {
                if i + 1 < args.len() {
                    wtime = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "btime" => {
                if i + 1 < args.len() {
                    btime = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "winc" => {
                if i + 1 < args.len() {
                    winc = args[i + 1].parse().unwrap_or(0);
                    i += 1;
                }
            }
            "binc" => {
                if i + 1 < args.len() {
                    binc = args[i + 1].parse().unwrap_or(0);
                    i += 1;
                }
            }
            "movestogo" => {
                if i + 1 < args.len() {
                    movestogo = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "infinite" => {
                limits.max_nodes = None;
                limits.max_time_ms = None;
            }
            _ => {}
        }
        i += 1;
    }

    // Adaptive time allocation when wtime/btime is given without movetime/nodes
    if limits.max_time_ms.is_none() && limits.max_nodes.is_none() {
        let (rem, opp, inc) = match stm {
            Color::White => (wtime, btime, winc),
            Color::Black => (btime, wtime, binc),
        };
        if let Some(ms) = rem {
            limits.max_time_ms = Some(allocate_move_time_ms(ms, opp, inc, movestogo, fullmove));
        } else if args.is_empty() {
            limits.max_nodes = Some(800);
        }
    }

    limits
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TimeRegime {
    Bullet,
    Blitz,
    RapidPlus,
}

fn classify_time_regime(rem_ms: u64, opp_ms: Option<u64>, inc_ms: u64) -> TimeRegime {
    let max_clock = rem_ms.max(opp_ms.unwrap_or(0));
    if max_clock < 90_000 && inc_ms < 2_000 {
        TimeRegime::Bullet
    } else if max_clock < 300_000 && (max_clock + inc_ms * 30) < 360_000 {
        TimeRegime::Blitz
    } else {
        TimeRegime::RapidPlus
    }
}

/// Computes adaptive move time in ms using clock comparison, increment, control speed, and move phase.
fn allocate_move_time_ms(
    rem_ms: u64,
    opp_ms: Option<u64>,
    inc_ms: u64,
    movestogo: Option<u64>,
    fullmove: u16,
) -> u64 {
    let safe_ms = rem_ms.saturating_sub(250).max(40);
    if rem_ms < 3_000 && inc_ms == 0 {
        return (rem_ms / 18).clamp(40, safe_ms);
    }

    let regime = classify_time_regime(rem_ms, opp_ms, inc_ms);
    let divisor = movestogo
        .unwrap_or(match regime {
            TimeRegime::Bullet => 26,
            TimeRegime::Blitz => 22,
            TimeRegime::RapidPlus => 18,
        })
        .max(8);

    let inc_share = if rem_ms < 15_000 {
        inc_ms * 55 / 100
    } else {
        inc_ms * 70 / 100
    };

    let mut alloc = (rem_ms / divisor) + inc_share;

    // Compare against opponent's clock: push deeper with time advantage, speed up when behind
    if let Some(opp) = opp_ms.filter(|&v| v > 0) {
        if rem_ms > opp * 4 / 3 && rem_ms > 15_000 {
            alloc = alloc * 5 / 4;
        } else if rem_ms * 10 < opp * 7 {
            alloc = alloc * 3 / 4;
        }
    }

    let phase_cap = if fullmove <= 5 {
        match regime {
            TimeRegime::Bullet => 750,
            TimeRegime::Blitz => 1_200,
            TimeRegime::RapidPlus => 1_500,
        }
    } else if fullmove <= 12 {
        match regime {
            TimeRegime::Bullet => 2_200,
            TimeRegime::Blitz => 4_500,
            TimeRegime::RapidPlus => 5_000,
        }
    } else {
        match regime {
            TimeRegime::Bullet => 3_200,
            TimeRegime::Blitz => {
                if opp_ms.is_some_and(|opp| rem_ms > opp * 4 / 3) && rem_ms > 45_000 {
                    6_500
                } else {
                    5_000
                }
            }
            TimeRegime::RapidPlus => {
                if rem_ms >= 600_000 && inc_ms >= 3_000 {
                    24_000
                } else if rem_ms >= 240_000 {
                    14_000
                } else if rem_ms >= 90_000 {
                    9_000
                } else {
                    5_500
                }
            }
        }
    };

    let hard_share_cap = (rem_ms / 10).max(120 + inc_share);
    alloc = alloc.min(phase_cap).min(hard_share_cap);
    alloc.clamp(40, safe_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_time_respects_regimes_and_opponent_clock() {
        // Bullet 1+0: fast cap
        let bullet = allocate_move_time_ms(60_000, Some(60_000), 0, None, 20);
        assert!(bullet <= 3_200 && bullet >= 1_500);

        // Rapid 8+3: starts capped at ~4-5s in early middlegame, scales up later
        let rapid_early = allocate_move_time_ms(480_000, Some(480_000), 3_000, None, 10);
        assert_eq!(rapid_early, 5_000);
        let rapid_deep = allocate_move_time_ms(450_000, Some(200_000), 3_000, None, 25);
        assert_eq!(rapid_deep, 14_000);

        // Blitz behind vs ahead on clock
        let blitz_ahead = allocate_move_time_ms(120_000, Some(60_000), 0, None, 20);
        let blitz_behind = allocate_move_time_ms(60_000, Some(120_000), 0, None, 20);
        assert!(blitz_ahead > blitz_behind);
    }
}
