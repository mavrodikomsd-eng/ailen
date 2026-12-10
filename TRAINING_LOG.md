# Ailen — Журнал сбора данных и обучения

Хронология всех этапов подготовки датасетов, тренировок и замеров моделей на ноутбуке (`RTX 4060 Laptop 8 GB VRAM`, `Ryzen 7 7435HS`, `32 GB RAM`).

---

## 1. Сбор и подготовка датасетов

| Этап | Источник и фильтрация | Объём | Примерное время | Папка |
|---|---|---:|---:|---|
| **База 1** | Lichess evals (`min_depth=12`) | `200,000` | `~40 сек` | `data/lichess` (перезаписано в `2M`) |
| **База 2** | Lichess evals (`min_depth=12`, 10 шардов) | `2,000,000` | `~7 мин` | `data/lichess/lichess_0000..0009.bin` |
| **База 3** | Lichess evals продолжение (`min_depth=12`, +6 шардов) | `+1,200,000` (итого `3.2M`) | `~5 мин` | `data/lichess/lichess_0010..0015.bin` |
| **Тактики (без SF)** | Lichess Puzzles (вилки, связки, маты; синтетический WDL) | `400,000` | `~1 мин` | `data/puzzles/` |
| **Тактики (Stockfish)** | Lichess Puzzles, откалиброванные полным Stockfish (`10K` узлов, `MultiPV=3`) | `60,000` | `~3.5 мин` | `data/puzzles_sf/` |
| **Эндшпили** | Генератор 4–11 фигур + Stockfish (`12K` узлов, `UCI_ShowWDL`) | `25,000` | `~2 мин` | `data/endgames/` |
| **Ошибки `v1`** | `selfplay_fix.py` (`15` партий `v1`, зевки `>= 60 cp` ×2) | `921` (`325` ошибок) | `~1 мин` | `data/fixes/` |
| **Witty стиль** | Партии `Witty_Alien` (Chess.com, `10.4 MB` PGN) + Stockfish (`8K` узлов, `style=0.55`) | `25,000` | `~1.5 мин` | `data/witty/shards/` |
| **GM стиль** | Партии `MagnusCarlsen`, `Hikaru`, `GothamChess`, `DanielNaroditsky`, `Firouzja2003` (`13.6 MB` PGN) + Stockfish (`8K` узлов, `style=0.25`) | `50,000` | `~3 мин` | `data/gm/shards/` |
| **База 4 (HQ)** | Lichess evals (`min_depth=18`, отбор глубоких оценок) | `+2,000,000` (итого `5.2M`) | `~22.5 мин` | `data/lichess/lichess_0016..0025.bin` |
| **Stockfish HQ** | Разнообразные миттельшпильные позиции + полный Stockfish (`15K` узлов, `MultiPV=4`) | `25,000` | `~5 мин` | `data/stockfish_hq/` |
| **Разбор `AilenBOT`** | Реальные партии `AilenBOT` на Lichess (`AilenBOT games.pgn` №25–43) + Stockfish (`15K` узлов) | `1,669` (`734` ошибок) | `~45 сек` | `data/fixes_bot/` |
| **Self-play `Medium v1`** | `selfplay_fix.py` (`10` партий `v1`, `512` узлов) + Stockfish (`15K` узлов) | `1,302` (`535` ошибок) | `~10 мин` | `data/fixes_medium_trial/` |
| **Эндшпили HQ** | Сложные окончания 4–11 фигур + глубокий Stockfish (`25K` узлов, `MultiPV=3`) | `25,000` | `~3 мин` | `data/endgames_hq/` |
| **База 5 (HQ2, под `Large`)** | Lichess evals (`min_depth=20`, `--skip 5200000`, 10 шардов) | `2,000,000` | — | `data/lichess_hq2/lichess_0000..0009.bin` |
| **База 6 (HQ3)** | Lichess evals (`min_depth=20`, `--skip 7200000`, 20 шардов) | `4,000,000` | — | `data/lichess_hq3/lichess_0000..0019.bin` |
| **Эндшпили HQ2** | Сложные окончания + Stockfish (`25K` узлов, `MultiPV=3`) | `30,000` | — | `data/endgames_hq2/` |
| **GM Clean стиль** | Победы `MagnusCarlsen`, `Hikaru`, `Firouzja2003` (фильтр `<= 30 cp` от Stockfish) | `7,839` | — | `data/gm_clean/` |
| **Разбор `AilenBOT` #2** | Партии `AilenBOT` №44–69 + ошибки vs Stockfish `2700` | `1,976` | — | `data/fixes_bot2/`, `data/fixes_sf2700/` |
| **Magnus стиль** | `385` побед Магнуса Карлсена (`data/magnus/shards`) | `15,804` | — | `data/magnus/shards/` |
| **База 7 (HQ4)** | Lichess evals (`min_depth=20`, `--skip 6000000`, 18 шардов) | `+3,500,000` | `~26 мин` | `data/lichess_hq4/lichess_0000..0017.bin` |
| **Эндшпили HQ3** | Сложные окончания 4–11 фигур + Stockfish (`8K` узлов, `MultiPV=4`) | `50,000` | `~5.5 мин` | `data/endgames_hq3/` |
| **Stockfish HQ2** | Миттельшпильные позиции + Stockfish (`8K` узлов, `MultiPV=4`) | `30,000` | `~3 мин` | `data/stockfish_hq2/` |
| **Фиксы `v3`** | `6` self-play партий `v3` (`991` ход) + `5` партий `AilenBOT` с Lichess (`1,224` позиции, `524` ошибки `>= 50 cp`, Stockfish `15K` узлов) | `1,224` | `~3 мин` | `data/fixes_v3/fix_0000.bin` |

---

## 2. Обучение моделей

| Модель | Параметры | Датасет | Эпохи / Настройки | Время на RTX 4060 | Скорость | Итоговый `val_loss` |
|---|---:|---|---|---:|---:|---:|
| **`ailen-tiny-v1`** | `615,388` | `200K` Lichess | 4 эп., `bs=512`, `BF16` | **~1.5 мин** | `~9,800 pos/s` | `2.8812` |
| **`ailen-small-v1`** | `3,238,316` | `2M` Lichess | 3 эп., `bs=512`, `BF16` | **~32 мин** | `~3,160 pos/s` | `2.3089` |
| **`ailen-small-v2`** | `3,238,316` | `2.42M` (с синт. пазлами, `--resume v1`) | 2 эп., `bs=512`, `lr=4e-4` | **~25 мин** | `~3,180 pos/s` | `2.0782` |
| **`ailen-small-v3`** | `3,238,316` | `3.285M` (чистый Stockfish-микс) | 3 эп., `bs=512`, `BF16` | **~54.5 мин** | `~2,940 pos/s` | `2.2339` |
| **`ailen-small-v3-witty`** | `3,238,316` | `285K` (база + тактики + `Witty`, `--resume v3`) | 1 эп., `bs=512`, `lr=2.5e-4` | **~1.5 мин** | `~3,180 pos/s` | `2.0228` |
| **`ailen-small-v3-gm`** | `3,238,316` | `310K` (база + тактики + `GM`, `--resume v3`) | 1 эп., `bs=512`, `lr=2.5e-4` | **~1.7 мин** | `~3,000 pos/s` | `2.0452` |
| **`ailen-medium-v1`** | `10,485,332` | `5.31M` (`5.2M` Lichess + `puzzles_sf` + `endgames` + `stockfish_hq` + `fixes_bot`) | 3 эп., `bs=512`, `lr=1e-3`, `BF16` | **3 ч 08 мин** | `~1,400 pos/s` | `2.1470` |
| **`ailen-medium-v1.1`** | `10,485,332` | `186.6K` (self-play `fixes_medium_trial` + `fixes_bot` + `endgames` + `puzzles_sf` + `witty` + `gm`, `--resume v1`) | 2 эп., `bs=512`, `lr=2e-4`, `BF16` | **~2 мин** | `~3,220 pos/s` | `1.7334` |
| **`ailen-medium-v1.2`** | `10,485,332` | `188.3K` (`+fixes_bot` №25–43, `--resume v1.1`) | 2 эп., `bs=512`, `lr=1.5e-4`, `BF16` | **~2 мин** | `~2,980 pos/s` | `1.7357` |
| **`ailen-medium-v1.3`** | `10,485,332` | `138.3K` (чистая смесь: `endgames_hq` + `endgames` + `stockfish_hq` + `puzzles_sf` + `fixes`, без `witty`/`gm`, `--resume v1.2`) | 2 эп., `bs=512`, `lr=1e-4`, `BF16` | **~1.5 мин** | `~3,100 pos/s` | `1.5135` |
| **`ailen-medium-v1.4`** | `10,485,332` | `+1,396` фиксов из поражений/ничьих `v1.3` (`--resume v1.3`) | 2 эп., `bs=512`, `BF16` | **~1.5 мин** | — | **`1.4741`** |
| **`ailen-medium-v1.4-magnus`** | `10,485,332` | `+15,804` позиций из 385 побед Магнуса Карлсена (`--resume v1.4`) | `BF16`, экспорт `FP16/FP32` | — | — | `1.4785` |
| **`ailen-transformer-v1`** | `3,140,252` | `2.07M` позиций (`ChessformerNet`, 8 слоёв, 6 голов) | 2 эп., `BF16` | — | — | `2.7688` |
| **`ailen-small-v4-distill`** | `3,238,316` | `2.08M` (`data/lichess_hq2` + `puzzles_sf` + `endgames_hq` + `stockfish_hq` + `magnus`), онлайн-дистилляция от `medium-v1.4-magnus`, `--resume small-v3` | 2 эп., `bs=512`, `lr=4e-4`, `BF16` | **~16 мин** | **`~4,450 pos/s`** | `2.2391` |
| **`ailen-medium-v2`** | `10,485,332` | `6.54M` с нуля (`lichess_hq2` + `lichess_hq3` + `puzzles` + `puzzles_sf` + `stockfish_hq` + `endgames_hq/hq2`) | 2 эп., `bs=512`, `lr=1.2e-3`, `BF16` | **~62 мин** | **`~3,464 pos/s`** | `2.0599` |
| **`ailen-medium-v2.1`** | `10,485,332` | `149.8K` (`puzzles_sf` + `stockfish_hq` + `endgames_hq/hq2` + `gm_clean` + `fixes_bot2` + `fixes_sf2700`, `--resume v2`) | 2 эп., `bs=512`, `lr=1.5e-4`, `BF16` | **~1.5 мин** | **`~3,089 pos/s`** | **`1.5208`** |
| **`ailen-large-v1`** | `25,736,268` | `10.12M` (`lichess_hq2/hq3/hq4` + `puzzles` + `puzzles_sf` + `stockfish_hq/hq2` + `endgames_hq/hq2/hq3`) | 2 эп., `bs=512`, `lr=1e-3`, `BF16` | **3 ч 20 мин** | `~1,671 pos/s` | `2.0586` |
| **`ailen-large-v1.1`** | `25,736,268` | `229.8K` (`puzzles_sf` + `stockfish_hq/hq2` + `endgames_hq/hq2/hq3` + `gm_clean` + `fixes_bot2` + `fixes_sf2700`, `--resume large-v1`) | 2 эп., `bs=512`, `lr=1.5e-4`, `BF16` | **~4.5 мин** | `~1,675 pos/s` | `1.5704` |
| **`ailen-medium-v3`** | `10,485,332` | `4.13M` (`lichess_hq4` + `puzzles` + `puzzles_sf` + `stockfish_hq/hq2` + `endgames_hq/hq2/hq3` + `gm_clean` + `fixes`), онлайн-дистилляция от `large-v1.1`, `--resume medium-v2.1` | 1 эп., `bs=512`, `lr=2.5e-4`, `alpha=0.65`, `T=1.5`, `BF16` | **~32 мин** | **`~2,095 pos/s`** | `2.0500` |
| **`ailen-medium-v3.1`** | `10,485,332` | `229.8K` Stage 2 догон (`--resume medium-v3`) | 2 эп., `bs=512`, `lr=1e-4`, `BF16` | **~2.5 мин** | `~3,232 pos/s` | `1.5721` |
| **`ailen-medium-v3.2`** | `10,485,332` | `231.0K` (`fixes_v3` + `puzzles_sf` + `stockfish_hq/hq2` + `endgames_hq/hq2/hq3` + `gm_clean` + `fixes`), дистилляция-доводка от `large-v1.1`, `--resume medium-v3` | 2 эп., `bs=512`, `lr=6e-5`, `alpha=0.45`, `T=1.5`, `BF16` | **~3.5 мин** | `~2,089 pos/s` | `1.5893` |

---

## 3. Замеры тактики и силы игры

| Модель | Тактика (`puzzles_sf`, 2000) | WDL | Матч vs Stockfish (`eval_elo.py`) |
|---|---|---|---|
| `ailen-tiny-v1` | Top-1 `37.5%` / Top-3 `62.6%` | `54.3%` | vs SF `1500`: `0/1/7` (`6.2%`, `~1030 Elo`) |
| `ailen-small-v1` | Top-1 `68.2%` / Top-3 `88.4%` | `61.2%` | vs SF `1500`: `5/3/0` (`81.2%`, `~1755 Elo`) · vs SF `1800`: `1/3/4` (`~1663`) |
| `ailen-small-v3` | Top-1 `81.3%` / Top-3 `95.3%` | `73.6%` | vs SF `1800`: `3/5/0` (`~1937`) · vs SF `2000` (`800` узлов): `0/7/1` (`~1956`) |
| `ailen-medium-v1` | Top-1 `83.2%` / Top-3 `97.0%` | `72.5%` | vs SF `2000` (`800` уз.): `0/7/1` (`~1956`) · vs SF `2100` (`2500` уз., до фиксов MCTS): `1/10/1` (`~2100`) |
| `ailen-medium-v1.1` | Top-1 `86.5%` / Top-3 `97.4%` | `75.0%` | vs SF `2200` (`2500` уз., с LCB/mop-up): `8/0/0` (`100%`) · vs SF `2500`: **`6/1/1` (`81.2%`, `~2755 Elo`)** |
| `ailen-medium-v1.2` | Top-1 `88.6%` / Top-3 `98.0%` | `75.9%` | — |
| `ailen-medium-v1.3` | Top-1 `90.0%` / Top-3 `98.0%` | `79.8%` | vs SF `2650` (`2500` уз.): `1/3/4` (`31.2%`, `~2513 Elo`) · Турнир #3: `14.5/20` (наравне со `Stockfish-2650`) |
| `ailen-medium-v1.4` | Top-1 `90.6%` / **Top-3 `98.4%`** | **`80.0%`** | Лучший `val_loss` (`1.4741`) |
| `ailen-medium-v1.4-magnus` | **Top-1 `91.0%`** / Top-3 `98.3%` | `79.5%` | Рекорд Top-1 на `puzzles_sf`; `83.2%` / `86.9%` WDL на незнакомых `puzzles_0001` |
| `ailen-transformer-v1` | Top-1 `54.5%` / Top-3 `78.7%` | `66.8%` | Экспериментальный трансформер (`ChessformerNet`) |
| `ailen-small-v4-distill` | **Top-1 `84.8%`** / Top-3 `96.8%` | **`75.9%`** | +5.0% тактики к `small-v3`; матч vs `medium-v1.4-magnus` @ 300ms: `2.5/6` (`2/1/3`) |
| `ailen-medium-v2` | Top-1 `87.1%` / Top-3 `98.0%` | `75.2%` | Новая база с нуля (`depth >= 20`): на `puzzles_0001` `83.4%` Top-1 и **`93.0%` WDL** (+6.1% к `v1.4-magnus`) |
| **`ailen-medium-v2.1`** | Top-1 `88.6%` / **Top-3 `98.4%`** | `76.8%` | Победа в матче vs `v1.4-magnus` (`4.5/8`); vs `SF 2650` (`2500` уз.): `1/2/5` (`25.0%`, `~2459 Elo`) |
| **`ailen-large-v1.1`** | Top-1 `90.0%` / Top-3 `98.5%` | `77.8%` | Учитель для дистилляции (`25.7M`); на `puzzles_0001`: `85.3%` Top-1 / `93.9%` WDL |
| **`ailen-medium-v3`** | Top-1 `88.6%` / **Top-3 `98.6%`** | `77.5%` | **vs `SF 2650` (`2500` уз.): `3/1/4` (`43.8%`, `~2606 Elo`)** · vs `v1.4-magnus`: `4.5/8` · **`97.4%` WDL** на `puzzles_0001` |
| `ailen-medium-v3.1` | Top-1 `89.6%` / Top-3 `98.4%` | `77.3%` | Эксперимент Stage 2 поверх дистилляции: `86.7%` Top-1 на `puzzles_0001`, но `~2513 Elo` vs `SF 2650` (`2/1/5`) |
| **`ailen-medium-v3.2`** | Top-1 `88.9%` / `98.5%` | `76.9%` | **Сбалансированный флагман `AilenBOT`:** **vs `SF 2650` (`2500` уз.): `2/2/4` (`37.5%`, `~2561 Elo`)** · рекорд **Top-3 `97.1%`** на `puzzles_0001` (`86.2%` Top-1, `93.1%` WDL) · `3.5/8` vs `v2.1` |

---

## 4. Обновления движка и инфраструктуры (после `v1.3`)

- **Движок (Rust):** добавлены `LCB` выбор корня, `endgame mop-up` (включая бонус за проталкивание пешек к превращению и ранний 50-move decay), адаптивный размер батча по времени (`64 / 128 / 256`), zero-alloc проход по листьям, **Tree Reuse** между ходами, `Eval Cache (tt)` для перестановок и таблицы эндшпиля **Syzygy 3–4–5** (`shakmaty-syzygy`, `290` файлов в `syzygy/`).
- **Дистилляция (`python/distill.py`):** онлайн-перенос знаний от `ailen-medium-v1.4-magnus` в быструю `ailen-small-v4-distill` в `BF16` с автоэкспортом `.onnx` и `-fp16.onnx`.
- **Экспорт ONNX (`export_onnx.py`):** смешанный `FP16Wrapper` (тело в FP16, `policy` и `value` головы в FP32, что убрало переполнение `inf` в логитах).
- **Ailen Arena (`arena/`):** добавлена живая панель **`AilenBOT (Lichess)`** (`/api/bot_status`) с текущим статусом, рейтингами и прямой ссылкой на игру + группировка моделей по категориям.
