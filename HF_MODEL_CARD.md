---
license: mit
language:
- ru
- en
tags:
- chess
- mcts
- onnx
- pytorch
- resnet
- squeeze-and-excitation
- reinforcement-learning
- uci
library_name: onnxruntime
---

# Ailen Chess Engine — Model Zoo (ONNX & PyTorch)

**Ailen** — нейросетевой шахматный UCI-движок на Rust (`cozy-chess` + `ort` CUDA/FP16 + `shakmaty-syzygy`) с собственной линейкой сетей **Dense ResNet + Squeeze-and-Excitation (SE)**, факторизованной Policy-головой (`4168` ходов) и WDL Value-головой (`[Win, Draw, Loss]`).

- **Код движка, пайплайн обучения и веб-Арена:** [github.com/mavrodikomsd-eng/ailen](https://github.com/mavrodikomsd-eng/ailen)

---

## Линейка моделей

| Файл | Параметры | Формат | Тактика Top-1 / Top-3 (`puzzles_sf`) | WDL | Примечание |
|---|---:|---|---|---:|---|
| `ailen-medium-v1.3-fp16.onnx` | `10,485,332` | Mixed FP16/FP32 (`20.4 MB`) | **90.0% / 98.0%** | **79.8%** | **Флагман для игры** (`~2513` vs SF 2650, `8K+ pos/s` GPU) |
| `ailen-medium-v1.3.onnx` / `.pt` | `10,485,332` | FP32 (`40.1 MB`) | **90.0% / 98.0%** | **79.8%** | Чистая FP32-версия флагмана |
| `ailen-medium-v1.2.onnx` / `.pt` | `10,485,332` | FP32 (`40.1 MB`) | 88.6% / 98.0% | 75.9% | После дообучения на партиях Lichess |
| `ailen-medium-v1.1-fp16.onnx` | `10,485,332` | FP16 (`20.1 MB`) | 86.5% / 97.4% | 75.0% | Self-play + эндшпили (`~2755` vs SF 2500) |
| `ailen-medium-v1-fp16.onnx` | `10,485,332` | FP16 (`20.1 MB`) | 83.2% / 97.0% | 72.5% | База `Medium` на `5.31M` позиций |
| `ailen-small-v3-witty-fp16.onnx` | `3,238,316` | FP16 (`6.2 MB`) | 79.7% / 93.8% | 89.9% | Агрессивный стиль (`Witty_Alien`), пуля/блиц |
| `ailen-small-v3-gm-fp16.onnx` | `3,238,316` | FP16 (`6.2 MB`) | 78.7% / 93.7% | 86.6% | Позиционный GM-стиль |
| `ailen-small-v3-fp16.onnx` | `3,238,316` | FP16 (`6.2 MB`) | 78.2% / 93.6% | 85.4% | Чистая база `Small` (`~1956` vs SF 2000) |
| `ailen-tiny-v1.onnx` | `615,388` | FP32 (`2.4 MB`) | 37.5% / 62.6% | 54.3% | Ультра-лёгкий бейзлайн (`~1030 Elo`) |

---

## Быстрое использование с `ailen.exe`

```text
uci
setoption name WeightsFile value weights/ailen-medium-v1.3-fp16.onnx
setoption name BatchSize value 256
setoption name SyzygyPath value syzygy
position startpos
go movetime 2000
```

## Использование из Python (`onnxruntime`)

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("ailen-medium-v1.3-fp16.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
board_planes = np.zeros((1, 20, 8, 8), dtype=np.float32)  # side-to-move oriented [B, 20, 8, 8]
policy_logits, wdl_probs = sess.run(["policy_logits", "wdl_probs"], {"board_planes": board_planes})
```
