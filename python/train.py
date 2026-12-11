import argparse
import glob
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from encoding import POLICY_SIZE, SHARD_DTYPE, unpack_planes_batch
from model import AILEN_PRESETS, AilenNet, INPUT_PLANES


class ShardDataset(Dataset):
    def __init__(self, shard_paths: list[Path], start_ratio: float = 0.0, end_ratio: float = 1.0):
        self.arrays = []
        self.cum_sizes = [0]
        for p in shard_paths:
            arr = np.memmap(p, dtype=SHARD_DTYPE, mode="r")
            n = len(arr)
            s = int(n * start_ratio)
            e = int(n * end_ratio)
            if e > s:
                self.arrays.append(arr[s:e])
                self.cum_sizes.append(self.cum_sizes[-1] + (e - s))

    def __len__(self) -> int:
        return self.cum_sizes[-1]

    def __getitem__(self, idx: int):
        # Binary search shard index
        lo, hi = 0, len(self.arrays) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.cum_sizes[mid] <= idx:
                lo = mid
            else:
                hi = mid - 1
        rec = self.arrays[lo][idx - self.cum_sizes[lo]]
        return (
            np.array(rec["planes_bb"], copy=True),
            int(rec["halfmove"]),
            np.array(rec["wdl"], copy=True),
            np.array(rec["move_indices"], copy=True),
            np.array(rec["move_probs"], copy=True),
        )


def collate_batch(batch):
    planes_bb = np.stack([b[0] for b in batch], axis=0)
    halfmove = np.array([b[1] for b in batch], dtype=np.uint8)
    x = unpack_planes_batch(planes_bb, halfmove)
    wdl = np.stack([b[2] for b in batch], axis=0)
    move_idx = np.stack([b[3] for b in batch], axis=0).astype(np.int64)
    move_prob = np.stack([b[4] for b in batch], axis=0)
    return (
        torch.from_numpy(x),
        torch.from_numpy(wdl),
        torch.from_numpy(move_idx),
        torch.from_numpy(move_prob),
    )


class ModelEMA:
    """Maintains an exponential moving average of model weights and buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        if decay > 0.0:
            for k, v in model.state_dict().items():
                self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        if self.decay <= 0.0:
            return
        d = self.decay
        for k, v in model.state_dict().items():
            if not v.is_floating_point():
                self.shadow[k].copy_(v)
            else:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def apply_shadow(self, model: torch.nn.Module):
        if self.decay <= 0.0:
            return
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    def restore(self, model: torch.nn.Module):
        if self.decay <= 0.0 or not self.backup:
            return
        model.load_state_dict(self.backup, strict=True)
        self.backup = {}


def apply_surprise_weights(per_sample_loss: torch.Tensor, power: float) -> torch.Tensor:
    if power <= 0.0:
        return per_sample_loss.mean()
    with torch.no_grad():
        mean_l = per_sample_loss.mean().clamp_min(1e-4)
        w = (per_sample_loss / mean_l).pow(power).clamp(0.5, 2.5)
        w = w / w.mean().clamp_min(1e-4)
    return (per_sample_loss * w).mean()


def compute_loss(model, x, wdl, move_idx, move_prob, value_weight: float, surprise_power: float = 0.0):
    policy_logits, wdl_logits = model.forward_logits(x)
    policy_logits = policy_logits.float()
    wdl_logits = wdl_logits.float()

    # Build sparse soft policy target on device in float32
    target_policy = torch.zeros_like(policy_logits)
    target_policy.scatter_add_(1, move_idx, move_prob.float())

    log_probs = F.log_softmax(policy_logits, dim=-1)
    per_policy = -(target_policy * log_probs).sum(dim=-1)

    wdl_log_probs = F.log_softmax(wdl_logits, dim=-1)
    per_value = -(wdl.float() * wdl_log_probs).sum(dim=-1)

    per_total = per_policy + value_weight * per_value
    total_loss = apply_surprise_weights(per_total, surprise_power)
    return total_loss, per_policy.mean().item(), per_value.mean().item()


def export_model_onnx(model: AilenNet, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().to("cpu")
    dummy = torch.randn(2, INPUT_PLANES, 8, 8, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(out_path),
        input_names=["board_planes"],
        output_names=["policy_logits", "wdl_probs"],
        dynamic_axes={
            "board_planes": {0: "batch"},
            "policy_logits": {0: "batch"},
            "wdl_probs": {0: "batch"},
        },
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Train Ailen neural chess model")
    parser.add_argument("--preset", choices=list(AILEN_PRESETS.keys()), default="tiny")
    parser.add_argument("--data", nargs="+", required=True, help="Directories or .bin shard globs")
    parser.add_argument("--out-name", type=str, default="ailen-tiny-v1")
    parser.add_argument("--weights-dir", type=str, default="weights")
    parser.add_argument("--resume", type=str, default=None, help="Optional .pt checkpoint for fine-tuning / warm-start")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--val-frac", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA weight decay (0 disables)")
    parser.add_argument("--surprise-power", type=float, default=0.35, help="Surprise loss weighting exponent (0 disables)")
    args = parser.parse_args()

    shard_paths: list[Path] = []
    for item in args.data:
        p = Path(item)
        if p.is_dir():
            shard_paths.extend(sorted(p.glob("*.bin")))
        else:
            shard_paths.extend(Path(g) for g in sorted(glob.glob(item)))

    if not shard_paths:
        raise SystemExit(f"No .bin shards found in {args.data}")

    train_ds = ShardDataset(shard_paths, start_ratio=0.0, end_ratio=1.0 - args.val_frac)
    val_ds = ShardDataset(shard_paths, start_ratio=1.0 - args.val_frac, end_ratio=1.0)
    print(f"Loaded {len(shard_paths)} shard(s): train={len(train_ds):,}, val={len(val_ds):,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_channels_last = device.type == "cuda" and args.preset != "transformer"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    print(f"Device: {device} (bf16={use_bf16}, channels_last={use_channels_last})")

    model = AilenNet.from_preset(args.preset)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed weights from {args.resume}")
    if use_channels_last:
        model.to(device, memory_format=torch.channels_last)
    else:
        model.to(device)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_batch,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_batch,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.05)
    ema = ModelEMA(model, decay=args.ema_decay)

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_val = math.inf

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        running_p = 0.0
        running_v = 0.0

        for step, (x, wdl, move_idx, move_prob) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last if use_channels_last else torch.contiguous_format)
            wdl = wdl.to(device, non_blocking=True)
            move_idx = move_idx.to(device, non_blocking=True)
            move_prob = move_prob.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, p_loss, v_loss = compute_loss(
                    model, x, wdl, move_idx, move_prob, args.value_weight, args.surprise_power
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            running_loss += loss.item()
            running_p += p_loss
            running_v += v_loss

            if step % 100 == 0 or step == len(train_loader):
                elapsed = time.time() - t0
                sps = (step * args.batch_size) / max(elapsed, 1e-3)
                print(
                    f"Epoch {epoch}/{args.epochs} [{step}/{len(train_loader)}] "
                    f"loss={running_loss/step:.4f} (p={running_p/step:.4f}, v={running_v/step:.4f}) "
                    f"{sps:.0f} pos/s"
                )

        ema.apply_shadow(model)
        if len(val_ds) > 0:
            model.eval()
            val_loss = 0.0
            val_steps = 0
            with torch.no_grad():
                for x, wdl, move_idx, move_prob in val_loader:
                    x = x.to(device, non_blocking=True, memory_format=torch.channels_last if use_channels_last else torch.contiguous_format)
                    wdl = wdl.to(device, non_blocking=True)
                    move_idx = move_idx.to(device, non_blocking=True)
                    move_prob = move_prob.to(device, non_blocking=True)
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        loss, _, _ = compute_loss(
                            model, x, wdl, move_idx, move_prob, args.value_weight, 0.0
                        )
                    val_loss += loss.item()
                    val_steps += 1
            avg_val = val_loss / max(1, val_steps)
            print(f"Epoch {epoch} val_loss={avg_val:.4f} (EMA={args.ema_decay > 0})")
        else:
            avg_val = running_loss / max(1, len(train_loader))

        if avg_val <= best_val:
            best_val = avg_val
            pt_path = weights_dir / f"{args.out_name}.pt"
            torch.save({"preset": args.preset, "model": model.state_dict()}, pt_path)
            onnx_path = weights_dir / f"{args.out_name}.onnx"
            export_model_onnx(model.to("cpu", memory_format=torch.contiguous_format), onnx_path)
            if use_channels_last:
                model.to(device, memory_format=torch.channels_last)
            else:
                model.to(device)
            print(f"Saved best checkpoint -> {pt_path} & {onnx_path}")
        ema.restore(model)


if __name__ == "__main__":
    main()
