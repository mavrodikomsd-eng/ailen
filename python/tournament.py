import argparse
import math
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import chess.pgn

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_AILEN = ROOT_DIR / "target" / "release" / "ailen.exe"
DEFAULT_SF = Path(r"C:\gitt\chess-analyzer\engines\stockfish.exe")


@dataclass
class Competitor:
    name: str
    kind: str  # "ailen" or "sf"
    weights: str | None = None
    sf_elo: int | None = None
    fixed_elo: float | None = None


def random_opening_board(plies: int, rng: random.Random) -> chess.Board:
    board = chess.Board()
    for _ in range(plies):
        if board.is_game_over():
            break
        moves = list(board.legal_moves)
        board.push(rng.choice(moves))
    if board.is_game_over():
        return chess.Board()
    return board


def open_engine(comp: Competitor, ailen_exe: Path, sf_exe: Path, batch_size: int):
    if comp.kind == "ailen":
        eng = chess.engine.SimpleEngine.popen_uci(str(ailen_exe), cwd=str(ROOT_DIR))
        weights_path = str((ROOT_DIR / comp.weights).resolve())
        eng.configure({
            "WeightsFile": weights_path,
            "BatchSize": batch_size,
            "OpeningTemp": 0,
            "UseBook": False,
        })
        return eng
    eng = chess.engine.SimpleEngine.popen_uci(str(sf_exe))
    eng.configure({
        "UCI_LimitStrength": True,
        "UCI_Elo": int(comp.sf_elo),
        "Threads": 1,
    })
    return eng


def play_game(
    white_eng: chess.engine.SimpleEngine,
    black_eng: chess.engine.SimpleEngine,
    white_limit: chess.engine.Limit,
    black_limit: chess.engine.Limit,
    start_board: chess.Board,
    white_name: str,
    black_name: str,
    pgn_file,
    pgn_lock: threading.Lock,
) -> float:
    board = start_board.copy()
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "Ailen Grand Round-Robin Tournament"
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    node = game.end()

    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 120:
        eng = white_eng if board.turn == chess.WHITE else black_eng
        lim = white_limit if board.turn == chess.WHITE else black_limit
        res = eng.play(board, lim)
        if res.move is None:
            break
        board.push(res.move)
        node = node.add_variation(res.move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        game.headers["Result"] = "1/2-1/2"
        score = 0.5
    elif outcome.winner == chess.WHITE:
        game.headers["Result"] = "1-0"
        score = 1.0
    else:
        game.headers["Result"] = "0-1"
        score = 0.0

    with pgn_lock:
        print(game, file=pgn_file, end="\n\n")
        pgn_file.flush()
    return score


def estimate_elos(competitors: list[Competitor], matrix: list[list[float]], games_played: list[list[int]]) -> list[float]:
    n = len(competitors)
    elos = [c.fixed_elo if c.fixed_elo is not None else 1900.0 for c in competitors]
    for _ in range(200):
        new_elos = elos[:]
        for i in range(n):
            if competitors[i].fixed_elo is not None:
                continue
            total_s = 0.0
            total_e = 0.0
            for j in range(n):
                if i == j or games_played[i][j] == 0:
                    continue
                g = games_played[i][j]
                exp_one = 1.0 / (1.0 + 10.0 ** ((elos[j] - elos[i]) / 400.0))
                total_s += matrix[i][j]
                total_e += g * exp_one
            if total_e > 0:
                # Damped logistic gradient step
                new_elos[i] = elos[i] + 25.0 * (total_s - total_e)
        elos = new_elos
    return elos


def main():
    parser = argparse.ArgumentParser(description="Round-robin tournament of all Ailen models and Stockfish tiers")
    parser.add_argument("--ailen-nodes", type=int, default=600)
    parser.add_argument("--sf-time-ms", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--games-per-pair", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--key-only", action="store_true", help="Run representative subset (11 participants)")
    parser.add_argument("--out-md", type=str, default="TOURNAMENT.md")
    parser.add_argument("--pgn-out", type=str, default="data/tournament_games.pgn")
    args = parser.parse_args()

    all_competitors = [
        Competitor("ailen-tiny-v1", "ailen", weights="weights/ailen-tiny-v1.onnx"),
        Competitor("ailen-small-v1", "ailen", weights="weights/ailen-small-v1.onnx"),
        Competitor("ailen-small-v2", "ailen", weights="weights/ailen-small-v2.onnx"),
        Competitor("ailen-small-v3", "ailen", weights="weights/ailen-small-v3-fp16.onnx"),
        Competitor("ailen-small-v3-witty", "ailen", weights="weights/ailen-small-v3-witty-fp16.onnx"),
        Competitor("ailen-small-v3-gm", "ailen", weights="weights/ailen-small-v3-gm-fp16.onnx"),
        Competitor("ailen-medium-v1", "ailen", weights="weights/ailen-medium-v1-fp16.onnx"),
        Competitor("ailen-medium-v1.1", "ailen", weights="weights/ailen-medium-v1.1-fp16.onnx"),
        Competitor("ailen-medium-v1.2", "ailen", weights="weights/ailen-medium-v1.2.onnx"),
        Competitor("ailen-medium-v1.3", "ailen", weights="weights/ailen-medium-v1.3-fp16.onnx"),
        Competitor("Stockfish-1500", "sf", sf_elo=1500, fixed_elo=1500.0),
        Competitor("Stockfish-1800", "sf", sf_elo=1800, fixed_elo=1800.0),
        Competitor("Stockfish-2100", "sf", sf_elo=2100, fixed_elo=2100.0),
        Competitor("Stockfish-2400", "sf", sf_elo=2400, fixed_elo=2400.0),
        Competitor("Stockfish-2650", "sf", sf_elo=2650, fixed_elo=2650.0),
    ]
    key_names = {
        "ailen-tiny-v1", "ailen-small-v1", "ailen-small-v3", "ailen-small-v3-witty",
        "ailen-medium-v1", "ailen-medium-v1.3",
        "Stockfish-1500", "Stockfish-1800", "Stockfish-2100", "Stockfish-2400", "Stockfish-2650",
    }
    competitors = [c for c in all_competitors if (not args.key_only or c.name in key_names)]

    n = len(competitors)
    score_mat = [[0.0] * n for _ in range(n)]
    games_mat = [[0] * n for _ in range(n)]
    w_cnt = [0] * n
    d_cnt = [0] * n
    l_cnt = [0] * n

    rng = random.Random(2026)
    pgn_path = ROOT_DIR / args.pgn_out
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    if pgn_path.exists():
        pgn_path.unlink()

    ailen_lim = chess.engine.Limit(nodes=args.ailen_nodes)
    sf_lim = chess.engine.Limit(time=args.sf_time_ms / 1000.0)

    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    total_pairs = len(pairs)
    lock = threading.Lock()
    done_cnt = [0]

    def run_pair(pair_idx: int, i: int, j: int, pgn_f):
        local_rng = random.Random(2026 + pair_idx * 17)
        eng_i = open_engine(competitors[i], DEFAULT_AILEN, DEFAULT_SF, args.batch_size)
        eng_j = open_engine(competitors[j], DEFAULT_AILEN, DEFAULT_SF, args.batch_size)
        lim_i = ailen_lim if competitors[i].kind == "ailen" else sf_lim
        lim_j = ailen_lim if competitors[j].kind == "ailen" else sf_lim
        pts_i = 0.0
        opening = None
        try:
            for g in range(args.games_per_pair):
                if g % 2 == 0:
                    opening = random_opening_board(4, local_rng)
                    s = play_game(eng_i, eng_j, lim_i, lim_j, opening, competitors[i].name, competitors[j].name, pgn_f, lock)
                else:
                    s_rev = play_game(eng_j, eng_i, lim_j, lim_i, opening, competitors[j].name, competitors[i].name, pgn_f, lock)
                    s = 1.0 - s_rev
                pts_i += s
                with lock:
                    score_mat[i][j] += s
                    score_mat[j][i] += (1.0 - s)
                    games_mat[i][j] += 1
                    games_mat[j][i] += 1
                    if s == 1.0:
                        w_cnt[i] += 1
                        l_cnt[j] += 1
                    elif s == 0.5:
                        d_cnt[i] += 1
                        d_cnt[j] += 1
                    else:
                        l_cnt[i] += 1
                        w_cnt[j] += 1
        finally:
            eng_i.quit()
            eng_j.quit()
        with lock:
            done_cnt[0] += 1
            print(f"[{done_cnt[0]:3d}/{total_pairs}] {competitors[i].name} vs {competitors[j].name}: {pts_i:.1f}-{args.games_per_pair - pts_i:.1f}", flush=True)

    with open(pgn_path, "a", encoding="utf-8") as pgn_f:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(run_pair, idx, i, j, pgn_f) for idx, (i, j) in enumerate(pairs)]
            for fut in as_completed(futs):
                fut.result()

    totals = [sum(score_mat[i]) for i in range(n)]
    sb = [sum(score_mat[i][j] * totals[j] for j in range(n) if i != j) for i in range(n)]
    elos = estimate_elos(competitors, score_mat, games_mat)

    order = sorted(range(n), key=lambda i: (totals[i], sb[i], elos[i]), reverse=True)

    lines = [
        "# Ailen Grand Round-Robin Tournament",
        "",
        f"Круговой турнир между всеми версиями нейросети **Ailen** (`{args.ailen_nodes}` узлов/ход, `OpeningTemp=0`) и калибровочными уровнями **Stockfish** (`{args.sf_time_ms} ms`/ход, `1` поток). Каждая пара сыграла **{args.games_per_pair} партии** (белыми и чёрными из одного случайного 4-полуходового дебюта). Всего сыграно **{total_pairs * args.games_per_pair} партий** (сохранены в `data/tournament_games.pgn`).",
        "",
        "> Примечание: локальный `lc0.exe` не участвовал, так как собран под CUDA 12.9 DLL и падает на драйвере 566.26 (CUDA 12.7) с кодом `0xC0000409` на всех бэкендах.",
        "",
        "## Итоговая таблица",
        "",
        "| # | Участник | Очки | Игры | W / D / L | % | Оценка Elo | SB |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, i in enumerate(order, 1):
        g_tot = w_cnt[i] + d_cnt[i] + l_cnt[i]
        pct = 100.0 * totals[i] / max(1, g_tot)
        elo_str = f"**{round(elos[i])}**" if competitors[i].fixed_elo is None else f"{int(elos[i])} (anchor)"
        lines.append(
            f"| {rank} | `{competitors[i].name}` | **{totals[i]:.1f}** | {g_tot} | {w_cnt[i]} / {d_cnt[i]} / {l_cnt[i]} | {pct:.1f}% | {elo_str} | {sb[i]:.1f} |"
        )

    lines.extend(["", "## Кросс-таблица (очки строки против столбца)", ""])
    header = "| Участник | " + " | ".join(f"{r}" for r in range(1, n + 1)) + " |"
    sep = "|---|" + "|".join("---:" for _ in range(n)) + "|"
    lines.extend([header, sep])
    for rank, i in enumerate(order, 1):
        row = [f"**{rank}. `{competitors[i].name}`**"]
        for j in order:
            row.append("—" if i == j else f"{score_mat[i][j]:.1f}")
        lines.append("| " + " | ".join(row) + " |")

    out_path = ROOT_DIR / args.out_md
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved tournament report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
