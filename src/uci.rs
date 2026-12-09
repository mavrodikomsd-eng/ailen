use std::io::{self, BufRead, Write};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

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

pub fn run_uci_loop() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut state = UciState::default();
    let mut engine = MctsEngine::new();
    let stop_flag = AtomicBool::new(false);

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
                writeln!(stdout, "uciok").ok();
                stdout.flush().ok();
            }
            "isready" => {
                writeln!(stdout, "readyok").ok();
                stdout.flush().ok();
            }
            "ucinewgame" => {
                state.pos = Position::startpos();
                engine.clear();
            }
            "position" => {
                parse_position(&mut state.pos, &tokens[1..]);
            }
            "setoption" => {
                handle_setoption(&mut state, &tokens[1..]);
            }
            "go" => {
                if state.use_book {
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

                let limits = parse_go_limits(
                    &tokens[1..],
                    state.pos.side_to_move(),
                    state.pos.board.fullmove_number(),
                );
                stop_flag.store(false, std::sync::atomic::Ordering::Relaxed);
                let result = engine.search_with_syzygy(
                    &state.pos,
                    state.evaluator.as_ref(),
                    &state.cfg,
                    &limits,
                    &stop_flag,
                    state.syzygy.as_deref(),
                );

                for line in &result.lines {
                    let pv_str = line.moves.join(" ");
                    writeln!(
                        stdout,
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
                    writeln!(stdout, "bestmove {} ponder {ponder}", result.best_move_uci).ok();
                } else {
                    writeln!(stdout, "bestmove {}", result.best_move_uci).ok();
                }
                stdout.flush().ok();
            }
            "d" => {
                writeln!(stdout, "{}", state.pos.board).ok();
                stdout.flush().ok();
            }
            "stop" => {
                stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            "quit" => break,
            _ => {}
        }
    }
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

    // Simple time allocation when wtime/btime is given without movetime/nodes
    if limits.max_time_ms.is_none() && limits.max_nodes.is_none() {
        let (rem, inc) = match stm {
            Color::White => (wtime, winc),
            Color::Black => (btime, binc),
        };
        if let Some(ms) = rem {
            let safe_ms = ms.saturating_sub(250).max(40);
            let mut alloc = if ms < 15_000 {
                (ms / 25) + (inc / 2)
            } else {
                let divisor = movestogo.unwrap_or(24).max(8);
                (ms / divisor) + (inc * 2 / 3)
            };
            if fullmove <= 5 {
                alloc = alloc.min(1200);
            } else {
                alloc = alloc.min((ms / 14).max(120)).min(4500);
            }
            limits.max_time_ms = Some(alloc.clamp(40, safe_ms));
        } else if args.is_empty() {
            limits.max_nodes = Some(800);
        }
    }

    limits
}
