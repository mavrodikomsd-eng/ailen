import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BOT_CFG = Path(r"C:\Ai-Workspace\ailen-lichess-bot\config.yml")
AIWS = Path(r"C:\Ai-Workspace\aiws.py")


def run_capture(cmd: list[str], title: str) -> str:
    print(f"\n=== {title} ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    print(f"Finished {title} in {time.time() - t0:.1f}s (exit={rc})", flush=True)
    if rc != 0:
        raise SystemExit(rc)
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Autonomous v7.1 build, train, match, HF upload, git & handoff")
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--skip-git", action="store_true")
    args = parser.parse_args()

    # 1. Release build (includes 24s RapidPlus cap + 29-plane support)
    run_capture(["cargo", "build", "--release"], "Step 1: Build release ailen.exe")

    # 2. Train v7.1 on all ~692K clean Stockfish v7 shards
    train_out = run_capture(
        [
            sys.executable,
            "-u",
            "python/train_v7.py",
            "--v6-ckpt",
            "weights/ailen-medium-v6.pt",
            "--data",
            "data/v7_featurized",
            "data/v7_featurized_new",
            "--out-name",
            "ailen-medium-v7.1",
            "--batch-size",
            "512",
            "--phase-a-epochs",
            "1",
            "--phase-b-epochs",
            "2",
            "--workers",
            "2",
        ],
        "Step 2: Train ailen-medium-v7.1 (692K Stockfish MultiPV=4)",
    )

    m_val = re.findall(r"After Phase B \+ BN recalibration val_loss=([0-9.]+) \(p=([0-9.]+), v=([0-9.]+)\)", train_out)
    m_cal = re.findall(r"WDL calibration T=([0-9.]+) \(val_wdl_ce=([0-9.]+)\)", train_out)
    val_str = f"val_loss={m_val[-1][0]} (p={m_val[-1][1]}, v={m_val[-1][2]})" if m_val else "done"
    cal_str = f"T={m_cal[-1][0]}, wdl_ce={m_cal[-1][1]}" if m_cal else "done"

    # 3. 16-game paired match v7.1 vs v6
    match_out = run_capture(
        [
            sys.executable,
            "-u",
            "python/match_eval.py",
            "--w1",
            "weights/ailen-medium-v7.1-fp16.onnx",
            "--w2",
            "weights/ailen-medium-v6-fp16.onnx",
            "--pairs",
            "8",
            "--nodes1",
            "1200",
            "--nodes2",
            "1200",
            "--workers",
            "2",
        ],
        "Step 3: 16-game paired match v7.1 vs v6",
    )

    m_res = re.findall(r"\[\s*\d+/16\] W/D/L:\s*(\d+)/(\d+)/(\d+)\s*\|\s*Score:\s*([0-9.]+)%\s*\|\s*Elo diff:\s*([+-]?[0-9.]+)", match_out)
    w, d, l, score_pct, elo_diff = m_res[-1] if m_res else ("0", "0", "0", "0.0", "0.0")
    promoted = float(score_pct) >= 50.0

    # 4. Update bot config if v7.1 >= 50% vs v6
    if promoted and BOT_CFG.exists():
        txt = BOT_CFG.read_text(encoding="utf-8")
        txt_new = re.sub(r'ailen-medium-v[0-9.]+-fp16', 'ailen-medium-v7.1-fp16', txt)
        BOT_CFG.write_text(txt_new, encoding="utf-8")
        print(f"\nUpdated {BOT_CFG} -> ailen-medium-v7.1-fp16", flush=True)

    # 5. Document in TRAINING_LOG.md & HF_MODEL_CARD.md
    log_p = ROOT_DIR / "TRAINING_LOG.md"
    log_txt = log_p.read_text(encoding="utf-8")
    entry = (
        f"\n| **`ailen-medium-v7.1`** | `10,499,156` | `~692K` (29 плоскостей: `v7_featurized` + `v7_tactical_hq` + `v7_endgames_hq`, "
        f"хирургия `v6`, Фаза A 1 эп. + Фаза B 2 эп. `L2-SP`, `EMA`, `BN` recal, `{cal_str}`) | "
        f"vs `v6` (`16` парт., `1200n`): **`{w}/{d}/{l}` (`{score_pct}%`, `{elo_diff} Elo`)** | {val_str} |\n"
    )
    if "ailen-medium-v7.1" not in log_txt:
        log_txt = log_txt + "\n### Авто-отчёт `v7.1`\n\n| Модель | Параметры | Обучение и данные | Матч | Валидация |\n|---|---:|---|---|---|\n" + entry
        log_p.write_text(log_txt, encoding="utf-8")

    # 6. Upload to Hugging Face if promoted and not skipped
    if promoted and not args.skip_hf:
        from huggingface_hub import HfApi
        api = HfApi()
        for local, remote in [
            ("weights/ailen-medium-v7.1.pt", "ailen-medium-v7.1.pt"),
            ("weights/ailen-medium-v7.1.onnx", "ailen-medium-v7.1.onnx"),
            ("weights/ailen-medium-v7.1-fp16.onnx", "ailen-medium-v7.1-fp16.onnx"),
        ]:
            print(f"Uploading {remote} to Hugging Face...", flush=True)
            api.upload_file(path_or_fileobj=str(ROOT_DIR / local), path_in_repo=remote, repo_id="mavrodikom/ailen", repo_type="model")

    # 7. Git commit & push + aiws handoff
    if not args.skip_git:
        subprocess.run(
            ["git", "add", "src/position.rs", "src/eval.rs", "src/mcts.rs", "src/uci.rs", "src/main.rs",
             "python/encoding.py", "python/model.py", "python/train_v7.py", "python/eval_puzzles.py",
             "python/finish_v7_1.py", "TRAINING_LOG.md"],
            cwd=str(ROOT_DIR),
        )
        subprocess.run(
            ["git", "commit", "-m", f"feat(v7.1): 29 tactical planes, 24s RapidPlus timer, v7.1 ({w}/{d}/{l} vs v6, {elo_diff} Elo)"],
            cwd=str(ROOT_DIR),
        )
        subprocess.run(["git", "push", "origin", "main"], cwd=str(ROOT_DIR))

    if AIWS.exists():
        subprocess.run(
            [
                sys.executable,
                str(AIWS),
                "handoff",
                "ailen",
                "--from",
                "script",
                "--summary",
                f"Automated v7.1 finished: {val_str}, {cal_str}; match vs v6 = {w}/{d}/{l} ({score_pct}%, {elo_diff} Elo); promoted={promoted}",
                "--pending",
                "Monitor AilenBOT on Lichess",
                "--tests",
                f"v7.1 vs v6: {w}/{d}/{l} ({score_pct}%, {elo_diff} Elo)",
                "--notes",
                "Autonomous finish_v7_1.py run",
            ],
            cwd=str(ROOT_DIR),
        )

    print("\n=== ALL DONE ===", flush=True)
    print(f"Match v7.1 vs v6: {w}/{d}/{l} ({score_pct}%, {elo_diff} Elo), promoted={promoted}", flush=True)
    print("Restart AilenBOT with: cd C:\\Ai-Workspace\\ailen-lichess-bot; py -3.12 -u lichess-bot.py", flush=True)


if __name__ == "__main__":
    main()
