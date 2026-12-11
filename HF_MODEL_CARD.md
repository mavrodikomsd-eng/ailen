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
| **`ailen-medium-v6-fp16.onnx`** | `10,485,332` | Mixed FP16/FP32 (`20.4 MB`) | **88.8% / 98.3%** | **77.5%** | **Текущий флагман `AilenBOT`:** прямое дообучение `v3` на чистом Stockfish `MultiPV=4` + 6–7-фигурки (`+88.7 Elo` vs `v3` в парном матче `9/2/5`) |
| `ailen-medium-v6.onnx` / `.pt` | `10,485,332` | FP32 (`40.1 MB`) | **88.8% / 98.3%** | **77.5%** | Чистая FP32/PyTorch-версия `v6` |
| `ailen-medium-v3.2-fp16.onnx` | `10,485,332` | Mixed FP16/FP32 (`20.4 MB`) | **88.9% / 98.5%** | **76.9%** | Дистилляция-доводка с фиксами `v3` (`97.1%` Top-3 на `puzzles_0001`) |
| `ailen-medium-v3.2.onnx` / `.pt` | `10,485,332` | FP32 (`40.1 MB`) | **88.9% / 98.5%** | **76.9%** | Чистая FP32/PyTorch-версия `v3.2` |
| **`ailen-medium-v3-fp16.onnx`** | `10,485,332` | Mixed FP16/FP32 (`20.4 MB`) | **88.6% / 98.6%** | **77.5%** | Базовая дистилляция от `large-v1.1` (`~2561 Elo` vs SF 2650 на 12 парт., `97.4%` WDL на `puzzles_0001`) |
| `ailen-medium-v3.onnx` / `.pt` | `10,485,332` | FP32 (`40.1 MB`) | **88.6% / 98.6%** | **77.5%** | Чистая FP32/PyTorch-версия флагмана `v3` |
| `ailen-large-v1.1-fp16.onnx` | `25,736,268` | Mixed FP16/FP32 (`49.5 MB`) | **90.0% / 98.5%** | **77.8%** | Тяжёлая модель-учитель (`10.12M` корпус `depth >= 20`, рапид/анализ) |
| `ailen-large-v1.1.onnx` / `.pt` | `25,736,268` | FP32 | **90.0% / 98.5%** | **77.8%** | FP32/PyTorch-версия `large-v1.1` |
| `ailen-medium-v2.1-fp16.onnx` | `10,485,332` | Mixed FP16/FP32 (`20.4 MB`) | 88.6% / 98.4% | 76.8% | Предыдущий флагман (`~2459` vs SF 2650, победа `4.5/8` vs `v1.4-magnus`) |
| `ailen-medium-v1.3-fp16.onnx` | `10,485,332` | Mixed FP16/FP32 (`20.4 MB`) | 90.0% / 98.0% | 79.8% | Классический флагман v1 (`~2513` vs SF 2650) |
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
