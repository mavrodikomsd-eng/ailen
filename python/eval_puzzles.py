import argparse
from pathlib import Path

import chess
import numpy as np
import torch

from encoding import SHARD_DTYPE, unpack_planes_batch
from model import AilenNet

ROOT_DIR = Path(__file__).resolve().parent.parent


def evaluate_puzzles_on_shard(
    onnx_or_pt_path: Path,
    shard_path: Path,
    count: int = 1000,
    batch_size: int = 128,
):
    arr = np.memmap(shard_path, dtype=SHARD_DTYPE, mode="r")
    n = min(count, len(arr))
    sub = arr[-n:]  # Take tail positions (least seen / validation slice)

    ckpt = torch.load(onnx_or_pt_path, map_location="cpu", weights_only=True)
    preset = ckpt.get("preset", "small")
    in_planes = ckpt.get("in_planes", 20)
    model = AilenNet.from_preset(preset, in_planes=in_planes)
    model.load_state_dict(ckpt["model"])
    model.eval()

    top1 = 0
    top3 = 0
    wdl_acc = 0

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            chunk = sub[start:end]
            x = torch.from_numpy(unpack_planes_batch(chunk["planes_bb"], chunk["halfmove"]))
            logits, wdl_probs = model(x)

            target_idx = chunk["move_indices"][:, 0]
            top3_preds = torch.topk(logits, k=3, dim=-1).indices.numpy()

            for i in range(end - start):
                t = int(target_idx[i])
                if top3_preds[i, 0] == t:
                    top1 += 1
                if t in top3_preds[i]:
                    top3 += 1

            pred_wdl_cls = wdl_probs.argmax(dim=-1).numpy()
            true_wdl_cls = chunk["wdl"].argmax(axis=-1)
            wdl_acc += int((pred_wdl_cls == true_wdl_cls).sum())

    del arr
    return {
        "model": onnx_or_pt_path.name,
        "count": n,
        "top1_pct": (top1 / n) * 100.0,
        "top3_pct": (top3 / n) * 100.0,
        "wdl_pct": (wdl_acc / n) * 100.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Ailen checkpoints on tactical puzzle shards")
    parser.add_argument("--shard", type=str, default="data/puzzles/puzzles_0003.bin")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--weights", nargs="*", default=None, help="Paths to .pt checkpoints")
    args = parser.parse_args()

    shard_path = Path(args.shard)
    if not shard_path.exists():
        raise SystemExit(f"Shard not found: {shard_path}")

    if args.weights:
        targets = [Path(w) for w in args.weights]
    else:
        targets = sorted((ROOT_DIR / "weights").glob("*.pt"))

    print(f"Tactical puzzle eval ({args.count} positions from {shard_path.name}):", flush=True)
    print("-" * 70, flush=True)
    for pt in targets:
        res = evaluate_puzzles_on_shard(pt, shard_path, count=args.count)
        print(
            f"{res['model']:26s} | Top-1: {res['top1_pct']:5.1f}% | Top-3: {res['top3_pct']:5.1f}% | WDL: {res['wdl_pct']:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
