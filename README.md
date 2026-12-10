<div align="center">

<img src="assets/ailen-avatar.png" alt="Ailen Chess Engine Avatar" width="220" />

# Ailen Chess Engine

**Нейросетевой шахматный UCI-движок на Rust с GPU-батчевым MCTS и собственной линейкой моделей Dense ResNet + SE**

*Назван в честь **Witty_Alien** — вдохновлён его нестандартными гамбитами и любовью к острым атакам.*

</div>

---

## Что такое Ailen

**Ailen** — это полноценный шахматный движок и тренировочный фреймворк, построенный с нуля под современные видеокарты:

- **Ядро поиска и правил (Rust):** генерация ходов на базе `cozy-chess` (magic bitboards), арена узлов MCTS (PUCT + FPU + Virtual Loss), батчевый инференс на видеокарте через `ort` (ONNX Runtime CUDA / CPU), поддержка дебютных книг **Polyglot `.bin`** и полный стандартный протокол **UCI** (`MultiPV`, `WDL`, `Contempt`, `OpeningTemp`, `WeightsFile`).
- **Нейросеть (PyTorch → ONNX):** единая параметризуемая архитектура **Dense ResNet + Squeeze-and-Excitation (SE)** с факторизованной Policy-головой (`4168` ходов) и Value-головой (`[Win, Draw, Loss]`).
- **Полный цикл данных и обучения (Python):** потоковая выгрузка дампа оценок и тактических задач Lichess, разметка PGN/эндшпилей через локальный Stockfish, цикл исправления собственных ошибок (`selfplay_fix.py`), обучение в `BF16` на RTX 4060 / облачных GPU и автоматический экспорт в `.onnx`.
- **Ailen Arena (Web UI):** локальное веб-приложение для матчей моделей друг против друга, игры мышкой **Человек vs Модель** и живого мониторинга **`AilenBOT` на Lichess** (рейтинг, статус, прямая ссылка на текущую партию).

---

## Архитектура системы

```text
+-------------------------------------------------------------------+
|                         Ailen UCI Engine (Rust)                   |
|                                                                   |
|  UCI Loop (uci.rs)  <--->  Polyglot .bin Book (polyglot.rs)       |
|         |                                                         |
|         v                                                         |
|  MCTS Engine (mcts.rs): PUCT + FPU + Virtual Loss + MultiPV       |
|         |                                                         |
|         |  батчи по 32–256 листьев                                |
|         v                                                         |
|  Position Encoder (position.rs): [B, 20, 8, 8] + move_map (4168)  |
|         |                                                         |
|         v                                                         |
|  OnnxEvaluator (eval.rs / ort 2.0 CUDA EP) <---> weights/*.onnx   |
+-------------------------------------------------------------------+
                                  ^
                                  |  ONNX export (opset 18)
+-------------------------------------------------------------------+
|                     PyTorch Training Pipeline                     |
|                                                                   |
|  Lichess Evals (prep_lichess.py) --\                              |
|  Tactical Puzzles (prep_puzzles.py) --+--> 208-byte Binary Shards |
|  Stockfish Endgames / PGN (gen_stockfish.py) --/     |            |
|  Self-Play Mistakes Fix (selfplay_fix.py) -----------+            |
|                                                      v            |
|                 train.py (BF16 AMP, AdamW, Cosine LR)             |
+-------------------------------------------------------------------+
```

### Представление позиции (вход нейросети `[B, 20, 8, 8]`)

Доска всегда переворачивается от лица стороны, делающей ход (`side-to-move perspective`), что сокращает симметрию вдвое:

| Плоскости | Содержимое |
|---|---|
| `0..6` | Свои фигуры (`P, N, B, R, Q, K`) |
| `6..12` | Фигуры соперника (`P, N, B, R, Q, K`) |
| `12..16` | Права на рокировку (`своя O-O`, `своя O-O-O`, `чужая O-O`, `чужая O-O-O`) |
| `16` | Клетка взятия на проходе (*en passant*) |
| `17` | Флаг повторения позиции (`>= 1` повторения в истории) |
| `18` | Счётчик правила 50 ходов (`halfmove_clock / 100.0`) |
| `19` | Константная плоскость `1.0` |

### Выходы нейросети

- **`policy_logits` (`[B, 4168]`):** факторизованная голова `Q_from @ K_to^T` (`64 × 64 = 4096` ходов, включая рокировки и превращение в ферзя) + `72` слота под недопревращения (`Knight`, `Bishop`, `Rook` на 8-й горизонтали).
- **`wdl_probs` (`[B, 3]`):** вероятности `[Win, Draw, Loss]` с точки зрения текущего игрока.

---

## Семейство моделей Ailen

Единая архитектура `AilenNet` в [python/model.py](python/model.py) масштабируется в 5 размеров и 3 функциональные ветки:

### Размеры линейки

| Пресет | Каналы × Блоки | Параметры | Вес `.onnx` (FP32) | Назначение по железу |
|---|---:|---:|---:|---|
| **`tiny`** | `64 × 6` | `615,388` | `~2.4 MB` | Быстрая обкатка пайплайна, сверхлёгкий инференс |
| **`small`** | `128 × 9` | `3,238,316` | `~12.4 MB` | Основная локальная модель под RTX 4060 (8 GB) |
| **`medium`** | `192 × 15` | `10,485,332` | `~40 MB` | Продвинутая модель (локально / облако) |
| **`large`** | `256 × 21` | `25,736,268` | `~98 MB` | Тяжёлая турнирная модель (облачные GPU) |
| **`huge`** | `320 × 31` | `58,937,156` | `~225 MB` | Флагман под H200 / RTX PRO 6000 |

### Ветки по назначению

1. **`Analyzer` / `Snapshot`:** плотная дистилляция от Stockfish и Lc0 с калиброванным `WDL` для точного разбора партий (`!!`, `!`, `??`).
2. **`Fighter` / `Self-Play`:** дообучение через игры с собой и исправление собственных зевков (`selfplay_fix.py`) на максимальный ELO.
3. **`Style` / `Thematic`:** быстрый fine-tuning поверх базовых весов под конкретный стиль — острые гамбиты или партии гроссмейстеров и стримеров (например, `Witty_Alien`).

---

## Текущие результаты моделей

### Тактический бенчмарк (`eval_puzzles.py`, 1 000 позиций без поиска — чистая интуиция сети)

Оценка проводилась на вилках, связках, рентгенах, вскрытых атаках и матовых задачах (`puzzles_0003.bin`) за **1 прямой прогон нейросети без MCTS**:

| Модель | Датасет и обучение | Top-1 точность хода | Top-3 точность хода | Точность WDL оценки |
|---|---|---:|---:|---:|
| **`ailen-tiny-v1`** | 200K Lichess evals (4 эпохи, ~1.5 мин) | `37.5%` | `62.6%` | `54.3%` |
| **`ailen-small-v1`** | 2M Lichess evals (3 эпохи, ~30 мин) | `68.2%` | `88.4%` | `61.2%` |
| **`ailen-small-v2`** | Микс `2.42M` (синтетические оценки пазлов, `val_loss=2.0782`) | **`79.6%`** | **`94.3%`** | **`93.7%`** |
| **`ailen-small-v3`** | Чистый микс `3.285M` (`3.2M` Lichess + `60K` пазлов Stockfish + `25K` эндшпилей, `val_loss=2.2339`) | `78.2%` | `93.6%` | `85.4%` |

### Рейтинг против Stockfish (`eval_elo.py`)

| Модель | Противник | Узлов/ход | W / D / L | Счёт | Оценка Elo |
|---|---|---:|---|---:|---:|
| `ailen-tiny-v1` | Stockfish (`UCI_Elo=1500`) | 400 | `0 / 1 / 7` | `6.2%` | `~1030` |
| `ailen-small-v1` | Stockfish (`UCI_Elo=1500`) | 400 | `5 / 3 / 0` | `81.2%` | `~1755` |
| `ailen-small-v2` | Stockfish (`UCI_Elo=1500`) | 400 | `6 / 1 / 1` | `81.2%` | `~1755` |
| `ailen-small-v1` | Stockfish (`UCI_Elo=1800`) | 600 | `1 / 3 / 4` | `31.2%` | `~1663` |
| `ailen-small-v2` | Stockfish (`UCI_Elo=1800`) | 600 | `0 / 4 / 4` | `25.0%` | `~1609` |
| `ailen-small-v3` | Stockfish (`UCI_Elo=1800`) | 600 | **`3 / 5 / 0`** | **`68.8%`** | **`~1937`** |
| `ailen-small-v3` | Stockfish (`UCI_Elo=2000`) | 800 | **`0 / 7 / 1`** | **`43.8%`** | **`~1956`** |

---

## Структура проекта

```text
ailen/
  Cargo.toml              # Rust-пакет (cozy-chess, ort 2.0 CUDA, rand)
  assets/
    ailen-avatar.png      # Логотип / аватарка движка
  src/
    lib.rs                # Экспорт модулей ядра
    main.rs               # Точка входа UCI-бинарника
    position.rs           # Обёртка доски, история повторений, энкодер [20, 8, 8]
    move_map.rs           # Маппинг ходов <-> индексы Policy (4168) и UCI-строки
    polyglot.rs           # Ридер дебютных книг Polyglot .bin + Zobrist 781
    eval.rs               # Трейт Evaluator, OnnxEvaluator (CUDA/CPU), HeuristicEvaluator
    mcts.rs               # Арена MCTS, PUCT, Virtual Loss, MultiPV, OpeningTemp
    uci.rs                # Обработка UCI-команд и опций
  tests/
    core_tests.rs         # 8/8 интеграционных тестов (Polyglot, MCTS, ONNX, рокировки)
  python/
    model.py              # AilenNet (Dense ResNet + SE + факторизованная Policy + WDL)
    encoding.py           # Паритетный энкодер и 208-байтный формат бинарного шарда
    prep_lichess.py       # Потоковый парсер базы оценок Lichess (.jsonl.zst)
    prep_puzzles.py       # Потоковый парсер тактических задач Lichess (.csv.zst)
    gen_stockfish.py      # Генератор/разметчик эндшпилей и PGN через Stockfish
    selfplay_fix.py       # Цикл: игра -> разбор зевков Stockfish -> шард исправлений
    train.py              # Обучение (BF16, AdamW, Cosine LR, --resume, экспорт .onnx)
    eval_puzzles.py       # Тактический бенчмарк моделей
    eval_elo.py           # Матчи моделей против Stockfish UCI_Elo
    verify_parity.py      # Тесты 1-в-1 паритета кодировки Python <-> Rust
  arena/
    server.py             # Локальный HTTP/UCI бэкенд для матчей и игры мышкой
    index.html            # Веб-доска с оценкой, WDL, графиком и нотацией
```

---

## Быстрый старт

### 1. Сборка и тестирование движка (Rust)

```powershell
cargo test
cargo build --release
```

Готовый бинарник: `target\release\ailen.exe`.

### 2. Запуск Ailen Arena (матчи моделей и игра мышкой)

```powershell
py -3.12 -u arena/server.py
```

Открой в браузере **http://127.0.0.1:8765**. В выпадающих списках можно выбрать любую модель из `weights/`, базовую эвристику или режим **«Человек (играть мышкой)»**.

### 3. Подготовка датасетов и обучение (Python)

Все бинарные шарды хранятся в сверхкомпактном формате (`208` байт на позицию — `1M` позиций занимает ~`208 MB` и читается через `np.memmap`):

```powershell
# 1. Выгрузить позиции из базы оценок Lichess
py -3.12 -u python/prep_lichess.py --max-positions 2000000 --shard-size 200000 --min-depth 12 --out-dir data/lichess

# 2. Выгрузить тактические задачи (вилки, связки, маты, жертвы)
py -3.12 -u python/prep_puzzles.py --max-positions 400000 --shard-size 100000 --out-dir data/puzzles

# 3. Сгенерировать эндшпили и разметить через локальный Stockfish
py -3.12 -u python/gen_stockfish.py --engine C:\gitt\chess-analyzer\engines\stockfish.exe --endgames --max-positions 25000 --threads 12 --out-dir data/endgames

# 4. Запустить обучение (или дообучение через --resume)
py -3.12 -u python/train.py --preset small --data data/lichess data/puzzles data/endgames --out-name ailen-small-v2 --epochs 3 --batch-size 512 --workers 0
```

### 4. Цикл починки собственных ошибок и замер силы

```powershell
# Сыграть 15 партий, найти зевки через Stockfish и упаковать в data/fixes
py -3.12 -u python/selfplay_fix.py --weights weights/ailen-small-v2.onnx --games 15

# Проверить тактику и ELO
py -3.12 -u python/eval_puzzles.py --count 1000
py -3.12 -u python/eval_elo.py --sf-elo 1500 --games 12 --nodes 400
```

---

## UCI-опции движка

| Опция | По умолчанию | Описание |
|---|---|---|
| `WeightsFile` | `<empty>` | Путь к `.onnx`-модели (при `<empty>` работает встроенная CPU-эвристика) |
| `UseCUDA` | `true` | Использовать GPU через CUDA Execution Provider с фоллбэком на CPU |
| `BatchSize` | `64` | Размер батча листьев MCTS (`1..512`) |
| `MultiPV` | `1` | Количество лучших вариантов в выводе `info ... multipv N` (`1..16`) |
| `Contempt` | `0` | Сдвиг оценки ничьей (`-50..50`) |
| `OpeningTemp` | `0` | Температура выбора ходов в первых 6 ходах (`0..200`, для разнообразия дебютов) |
| `UseBook` | `true` | Включить чтение дебютной книги Polyglot |
| `BookPath` | `<empty>` | Путь к `.bin` книге Polyglot |
| `SyzygyPath` | `<empty>` | Путь к папке с таблицами эндшпиля Syzygy 3–4–5 (автозагрузка из `./syzygy`, если папка есть) |

---

## Результаты и документация

- **[TOURNAMENT.md](TOURNAMENT.md)** — итоги кругового турнира (11 участников, 110 партий): **`ailen-medium-v1.3`** разделил 2–3 места по очкам со **`Stockfish-2650`** (`14.5 / 20`, `72.5%`, ничья `1.0–1.0` в личной встрече, `9.5 / 10` против всех остальных моделей Ailen).
- **[TRAINING_LOG.md](TRAINING_LOG.md)** — полный журнал сбора датасетов (более `14.9M` позиций, включая чистую базу `depth >= 20`), тренировок от `tiny` до **`ailen-large-v1.1`** (`25.7M`), дистиллированной **`ailen-medium-v3`** (`~2606 Elo` vs `SF-2650`) и сбалансированной **`ailen-medium-v3.2`** (`~2561 Elo` vs `SF-2650`, фиксы ошибок `v3`, новая боевая модель `AilenBOT`), а также `ailen-small-v4-distill` и **`ailen-transformer-v1`**.
- **[HF_MODEL_CARD.md](HF_MODEL_CARD.md)** — карточка моделей для Hugging Face Hub: **[huggingface.co/mavrodikom/ailen](https://huggingface.co/mavrodikom/ailen)** (веса `.onnx` / `.pt` и примеры запуска).
- **Поиск MCTS:** `LCB` выбор корня, `Eval Cache (tt)` для перестановок, `endgame mop-up` и поддержка 3–4–5-фигурных таблиц **Syzygy** (`shakmaty-syzygy`).
