use std::path::Path;
use std::sync::Mutex;

use cozy_chess::Piece;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;

use crate::move_map::{move_to_policy_index, POLICY_SIZE};
use crate::position::{
    Position, INPUT_PLANES, PLANE_SIZE, TENSOR_SIZE, TOTAL_PLANES, TOTAL_TENSOR_SIZE,
};

#[derive(Clone, Debug)]
pub struct EvalOutput {
    pub policy_logits: Vec<f32>,
    /// `[win, draw, loss]` probabilities from the side-to-move's perspective (sum = 1.0).
    pub wdl: [f32; 3],
}

/// Reusable flat output buffer for batched evaluation (avoids per-leaf Vec allocations).
#[derive(Default, Debug)]
pub struct BatchEvalOutput {
    pub policy_logits: Vec<f32>,
    pub wdl: Vec<[f32; 3]>,
}

pub trait Evaluator: Send + Sync {
    fn input_planes(&self) -> usize {
        INPUT_PLANES
    }

    fn evaluate_batch(&self, positions: &[&Position]) -> Vec<EvalOutput>;

    fn supports_preencoded(&self) -> bool {
        false
    }

    fn evaluate_preencoded(&self, _flat_planes: &[f32], _batch: usize, _out: &mut BatchEvalOutput) {
        unreachable!("evaluate_preencoded called on evaluator that does not support it");
    }

    fn evaluate_batch_flat(&self, positions: &[&Position], out: &mut BatchEvalOutput) {
        let evals = self.evaluate_batch(positions);
        out.policy_logits.clear();
        out.wdl.clear();
        out.policy_logits.reserve(evals.len() * POLICY_SIZE);
        out.wdl.reserve(evals.len());
        for ev in evals {
            out.policy_logits.extend_from_slice(&ev.policy_logits);
            out.wdl.push(ev.wdl);
        }
    }
}

struct OrtState {
    session: Session,
    input_buf: Vec<f32>,
}

/// ONNX Runtime evaluator supporting batched GPU (CUDA EP) and CPU inference.
pub struct OnnxEvaluator {
    _env: Environment,
    state: Mutex<OrtState>,
    pub backend: String,
    pub input_planes: usize,
}

fn detect_input_planes(session: &Session) -> usize {
    if let Some(inp) = session.inputs().first() {
        if let Some(shape) = inp.dtype().tensor_shape() {
            if let Some(&c) = shape.get(1) {
                if c == TOTAL_PLANES as i64 {
                    return TOTAL_PLANES;
                }
            }
        }
    }
    INPUT_PLANES
}

fn ensure_ort_env() -> Result<Environment, String> {
    #[cfg(target_os = "windows")]
    {
        let torch_lib = Path::new(
            r"C:\Users\admin\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib",
        );
        if torch_lib.exists() {
            let cur_path = std::env::var_os("PATH").unwrap_or_default();
            let mut paths = vec![torch_lib.to_path_buf()];
            paths.extend(std::env::split_paths(&cur_path));
            if let Ok(joined) = std::env::join_paths(paths) {
                std::env::set_var("PATH", joined);
            }
        }
    }

    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("onnxruntime.dll"));
        }
    }
    candidates.push(Path::new(
        r"C:\Users\admin\AppData\Local\Programs\Python\Python312\Lib\site-packages\onnxruntime\capi\onnxruntime.dll",
    ).to_path_buf());

    for dll in candidates {
        if dll.exists() {
            let builder = ort::init_from(&dll)
                .map_err(|e| format!("Failed to load ORT from {}: {e}", dll.display()))?;
            return builder
                .with_name("ailen")
                .build()
                .map_err(|e| format!("Failed to build ORT environment: {e}"));
        }
    }

    Err("onnxruntime.dll not found next to executable or in Python onnxruntime/capi".to_string())
}

impl OnnxEvaluator {
    pub fn load<P: AsRef<Path>>(path: P, prefer_cuda: bool) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let env = ensure_ort_env()?;

        if prefer_cuda {
            let cuda_res = Session::builder(&env)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    b.with_execution_providers([ort::ep::CUDA::default()
                        .with_tf32(true)
                        .with_conv_max_workspace(true)
                        .build()
                        .error_on_failure()])
                        .map_err(|e| e.to_string())
                })
                .and_then(|mut b| b.commit_from_file(path_ref).map_err(|e| e.to_string()));

            match cuda_res {
                Ok(session) => {
                    let input_planes = detect_input_planes(&session);
                    return Ok(Self {
                        _env: env,
                        state: Mutex::new(OrtState {
                            session,
                            input_buf: Vec::with_capacity(256 * input_planes * PLANE_SIZE),
                        }),
                        backend: "CUDA".to_string(),
                        input_planes,
                    });
                }
                Err(err) => {
                    println!("info string CUDA EP unavailable ({err}), trying DirectML");
                }
            }

            let dml_res = Session::builder(&env)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    b.with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
                        .map_err(|e| e.to_string())
                })
                .and_then(|mut b| b.commit_from_file(path_ref).map_err(|e| e.to_string()));

            match dml_res {
                Ok(session) => {
                    let input_planes = detect_input_planes(&session);
                    return Ok(Self {
                        _env: env,
                        state: Mutex::new(OrtState {
                            session,
                            input_buf: Vec::with_capacity(256 * input_planes * PLANE_SIZE),
                        }),
                        backend: "DirectML-GPU".to_string(),
                        input_planes,
                    });
                }
                Err(err) => {
                    println!("info string DirectML EP unavailable ({err}), falling back to CPU");
                }
            }
        }

        let session = Session::builder(&env)
            .map_err(|e| format!("Failed to create ORT session builder: {e}"))?
            .commit_from_file(path_ref)
            .map_err(|e| format!("Failed to load ONNX model '{}': {e}", path_ref.display()))?;

        let input_planes = detect_input_planes(&session);
        Ok(Self {
            _env: env,
            state: Mutex::new(OrtState {
                session,
                input_buf: Vec::with_capacity(256 * input_planes * PLANE_SIZE),
            }),
            backend: "CPU".to_string(),
            input_planes,
        })
    }
}

impl Evaluator for OnnxEvaluator {
    fn input_planes(&self) -> usize {
        self.input_planes
    }

    fn evaluate_batch(&self, positions: &[&Position]) -> Vec<EvalOutput> {
        let batch = positions.len();
        if batch == 0 {
            return Vec::new();
        }

        let planes = self.input_planes;
        let tensor_size = planes * PLANE_SIZE;
        let mut guard = self.state.lock().expect("ORT session mutex poisoned");
        let needed = batch * tensor_size;
        guard.input_buf.resize(needed, 0.0);

        for (i, pos) in positions.iter().enumerate() {
            let offset = i * tensor_size;
            if planes == TOTAL_PLANES {
                let dst: &mut [f32; TOTAL_TENSOR_SIZE] = (&mut guard.input_buf[offset..offset + TOTAL_TENSOR_SIZE])
                    .try_into()
                    .expect("exact 29-plane slice");
                pos.to_planes_29(dst);
            } else {
                let dst: &mut [f32; TENSOR_SIZE] = (&mut guard.input_buf[offset..offset + TENSOR_SIZE])
                    .try_into()
                    .expect("exact 20-plane slice");
                pos.to_planes(dst);
            }
        }

        let OrtState { session, input_buf } = &mut *guard;
        let input_tensor =
            TensorRef::from_array_view(([batch, planes, 8, 8], &input_buf[..needed]))
                .expect("valid input tensor shape");

        let outputs = session
            .run(ort::inputs!["board_planes" => input_tensor])
            .expect("ONNX inference failed");

        let (_, policy_data) = outputs["policy_logits"]
            .try_extract_tensor::<f32>()
            .expect("policy_logits must be f32 tensor");
        let (_, wdl_data) = outputs["wdl_probs"]
            .try_extract_tensor::<f32>()
            .expect("wdl_probs must be f32 tensor");

        let mut results = Vec::with_capacity(batch);
        for i in 0..batch {
            let p_start = i * POLICY_SIZE;
            let p_slice = &policy_data[p_start..p_start + POLICY_SIZE];
            let w_start = i * 3;
            let w_slice = &wdl_data[w_start..w_start + 3];
            results.push(EvalOutput {
                policy_logits: p_slice.to_vec(),
                wdl: [w_slice[0], w_slice[1], w_slice[2]],
            });
        }
        results
    }

    fn supports_preencoded(&self) -> bool {
        true
    }

    fn evaluate_preencoded(&self, flat_planes: &[f32], batch: usize, out: &mut BatchEvalOutput) {
        out.policy_logits.clear();
        out.wdl.clear();
        if batch == 0 {
            return;
        }
        let planes = self.input_planes;
        let needed = batch * planes * PLANE_SIZE;
        let mut guard = self.state.lock().expect("ORT session mutex poisoned");
        let input_tensor =
            TensorRef::from_array_view(([batch, planes, 8, 8], &flat_planes[..needed]))
                .expect("valid input tensor shape");

        let outputs = guard
            .session
            .run(ort::inputs!["board_planes" => input_tensor])
            .expect("ONNX inference failed");

        let (_, policy_data) = outputs["policy_logits"]
            .try_extract_tensor::<f32>()
            .expect("policy_logits must be f32 tensor");
        let (_, wdl_data) = outputs["wdl_probs"]
            .try_extract_tensor::<f32>()
            .expect("wdl_probs must be f32 tensor");

        out.policy_logits
            .extend_from_slice(&policy_data[..batch * POLICY_SIZE]);
        out.wdl.reserve(batch);
        for i in 0..batch {
            let w = i * 3;
            out.wdl.push([wdl_data[w], wdl_data[w + 1], wdl_data[w + 2]]);
        }
    }

    fn evaluate_batch_flat(&self, positions: &[&Position], out: &mut BatchEvalOutput) {
        let batch = positions.len();
        out.policy_logits.clear();
        out.wdl.clear();
        if batch == 0 {
            return;
        }

        let planes = self.input_planes;
        let tensor_size = planes * PLANE_SIZE;
        let mut guard = self.state.lock().expect("ORT session mutex poisoned");
        let needed = batch * tensor_size;
        guard.input_buf.resize(needed, 0.0);

        for (i, pos) in positions.iter().enumerate() {
            let offset = i * tensor_size;
            if planes == TOTAL_PLANES {
                let dst: &mut [f32; TOTAL_TENSOR_SIZE] = (&mut guard.input_buf[offset..offset + TOTAL_TENSOR_SIZE])
                    .try_into()
                    .expect("exact 29-plane slice");
                pos.to_planes_29(dst);
            } else {
                let dst: &mut [f32; TENSOR_SIZE] = (&mut guard.input_buf[offset..offset + TENSOR_SIZE])
                    .try_into()
                    .expect("exact 20-plane slice");
                pos.to_planes(dst);
            }
        }

        let OrtState { session, input_buf } = &mut *guard;
        let input_tensor =
            TensorRef::from_array_view(([batch, planes, 8, 8], &input_buf[..needed]))
                .expect("valid input tensor shape");

        let outputs = session
            .run(ort::inputs!["board_planes" => input_tensor])
            .expect("ONNX inference failed");

        let (_, policy_data) = outputs["policy_logits"]
            .try_extract_tensor::<f32>()
            .expect("policy_logits must be f32 tensor");
        let (_, wdl_data) = outputs["wdl_probs"]
            .try_extract_tensor::<f32>()
            .expect("wdl_probs must be f32 tensor");

        out.policy_logits.extend_from_slice(&policy_data[..batch * POLICY_SIZE]);
        out.wdl.reserve(batch);
        for i in 0..batch {
            let w = i * 3;
            out.wdl.push([wdl_data[w], wdl_data[w + 1], wdl_data[w + 2]]);
        }
    }
}

/// Fast CPU heuristic evaluator used as the baseline before loading an ONNX model.
#[derive(Default)]
pub struct HeuristicEvaluator;

impl HeuristicEvaluator {
    fn piece_value(piece: Piece) -> f32 {
        match piece {
            Piece::Pawn => 100.0,
            Piece::Knight => 320.0,
            Piece::Bishop => 330.0,
            Piece::Rook => 500.0,
            Piece::Queen => 900.0,
            Piece::King => 0.0,
        }
    }

    fn eval_cp(pos: &Position) -> f32 {
        let board = &pos.board;
        let stm = board.side_to_move();
        let opp = !stm;

        let pieces = [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
        ];

        let mut score = 0.0f32;
        for &p in &pieces {
            let val = Self::piece_value(p);
            let our_cnt = (board.pieces(p) & board.colors(stm)).len() as f32;
            let opp_cnt = (board.pieces(p) & board.colors(opp)).len() as f32;
            score += (our_cnt - opp_cnt) * val;
        }

        let center = cozy_chess::BitBoard(0x0000_0018_1800_0000u64);
        let our_center = (board.colors(stm) & center).len() as f32;
        let opp_center = (board.colors(opp) & center).len() as f32;
        score += (our_center - opp_center) * 18.0;

        score += 12.0;
        score
    }

    fn cp_to_wdl(cp: f32) -> [f32; 3] {
        let win_prob = 1.0 / (1.0 + (-cp / 350.0).exp());
        let draw_prob = (0.32 * (-(cp.abs() / 320.0).powi(2)).exp()).clamp(0.02, 0.35);
        let w = (win_prob * (1.0 - draw_prob)).clamp(0.0, 1.0);
        let l = ((1.0 - win_prob) * (1.0 - draw_prob)).clamp(0.0, 1.0);
        let d = (1.0 - w - l).max(0.0);
        [w, d, l]
    }
}

impl Evaluator for HeuristicEvaluator {
    fn evaluate_batch(&self, positions: &[&Position]) -> Vec<EvalOutput> {
        positions
            .iter()
            .map(|pos| {
                let mut logits = vec![-10.0f32; POLICY_SIZE];
                let stm = pos.side_to_move();
                let moves = pos.legal_moves();

                for mv in moves {
                    let is_castle = pos.is_castle_move(mv);
                    let idx = move_to_policy_index(mv, stm, is_castle);
                    let mut prior_score = 0.0f32;

                    if !is_castle {
                        if let Some(victim) = pos.board.piece_on(mv.to) {
                            let attacker = pos.board.piece_on(mv.from).unwrap_or(Piece::Pawn);
                            prior_score +=
                                (Self::piece_value(victim) - 0.1 * Self::piece_value(attacker))
                                    / 250.0;
                        }
                    } else {
                        prior_score += 0.6;
                    }

                    if let Some(promo) = mv.promotion {
                        prior_score += match promo {
                            Piece::Queen => 2.5,
                            Piece::Knight => 1.0,
                            _ => 0.3,
                        };
                    }

                    let file = mv.to.file() as usize;
                    let rank = mv.to.rank() as usize;
                    if (2..=5).contains(&file) && (2..=5).contains(&rank) {
                        prior_score += 0.25;
                    }

                    let mut next = pos.board.clone();
                    next.play_unchecked(mv);
                    if !next.checkers().is_empty() {
                        prior_score += 0.55;
                    }

                    logits[idx] = prior_score;
                }

                let cp = Self::eval_cp(pos);
                EvalOutput {
                    policy_logits: logits,
                    wdl: Self::cp_to_wdl(cp),
                }
            })
            .collect()
    }
}
