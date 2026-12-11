import argparse
import glob
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import AILEN_PRESETS, AilenNet
from train import ModelEMA, ShardDataset, apply_surprise_weights, collate_batch, export_model_onnx
from export_onnx import FP16Wrapper, INPUT_PLANES


def collect_shards(data_args: list[str]) -> list[Path]:
    shard_paths: list[Path] = []
    for item in data_args:
        p = Path(item)
        if p.is_dir():
            shard_paths.extend(sorted(p.glob("*.bin")))
        else:
            shard_paths.extend(Path(g) for g in sorted(glob.glob(item)))
    return shard_paths


def compute_distill_loss(
    student: AilenNet,
    teacher: AilenNet,
    x: torch.Tensor,
    wdl: torch.Tensor,
    move_idx: torch.Tensor,
    move_prob: torch.Tensor,
    alpha: float,
    temp: float,
    value_weight: float,
    use_bf16: bool,
    surprise_power: float = 0.0,
):
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            t_policy, t_wdl = teacher.forward_logits(x)
        t_policy = t_policy.float()
        t_wdl = t_wdl.float()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        s_policy, s_wdl = student.forward_logits(x)
    s_policy = s_policy.float()
    s_wdl = s_wdl.float()

    # Soft policy distillation (KL with temperature T)
    t_probs_T = F.softmax(t_policy / temp, dim=-1)
    s_log_probs_T = F.log_softmax(s_policy / temp, dim=-1)
    per_kl_policy = F.kl_div(s_log_probs_T, t_probs_T, reduction="none").sum(dim=-1) * (temp * temp)

    # Hard/sparse dataset target CE
    target_policy = torch.zeros_like(s_policy)
    target_policy.scatter_add_(1, move_idx, move_prob.float())
    s_log_probs = F.log_softmax(s_policy, dim=-1)
    per_ce_policy = -(target_policy * s_log_probs).sum(dim=-1)

    per_policy_loss = alpha * per_kl_policy + (1.0 - alpha) * per_ce_policy

    # WDL distillation + true WDL target
    t_wdl_probs = F.softmax(t_wdl, dim=-1)
    s_log_wdl = F.log_softmax(s_wdl, dim=-1)
    per_kl_wdl = F.kl_div(s_log_wdl, t_wdl_probs, reduction="none").sum(dim=-1)
    per_ce_wdl = -(wdl.float() * s_log_wdl).sum(dim=-1)
    per_value_loss = alpha * per_kl_wdl + (1.0 - alpha) * per_ce_wdl

    per_total = per_policy_loss + value_weight * per_value_loss
    total_loss = apply_surprise_weights(per_total, surprise_power)
    ce_policy = per_ce_policy.mean()
    ce_wdl = per_ce_wdl.mean()
    hard_val_loss = ce_policy + value_weight * ce_wdl
    return total_loss, hard_val_loss.item(), ce_policy.item(), ce_wdl.item()


def export_fp16_onnx(model: AilenNet, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = FP16Wrapper(model.eval().to("cpu")).eval()
    dummy = torch.randn(2, INPUT_PLANES, 8, 8, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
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
    parser = argparse.ArgumentParser(description="Online knowledge distillation from teacher AilenNet to student")
    parser.add_argument("--teacher", required=True, help="Path to teacher .pt checkpoint")
    parser.add_argument("--preset", choices=list(AILEN_PRESETS.keys()), default="small")
    parser.add_argument("--resume", type=str, default=None, help="Optional student .pt checkpoint for warm start")
    parser.add_argument("--data", nargs="+", required=True, help="Directories or .bin shard globs")
    parser.add_argument("--out-name", type=str, default="ailen-small-v4-distill")
    parser.add_argument("--weights-dir", type=str, default="weights")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--alpha", type=float, default=0.65, help="Weight of teacher KL vs dataset targets")
    parser.add_argument("--temp", type=float, default=1.5, help="Distillation temperature")
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--val-frac", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA weight decay (0 disables)")
    parser.add_argument("--surprise-power", type=float, default=0.35, help="Surprise loss weighting exponent (0 disables)")
    args = parser.parse_args()

    shard_paths = collect_shards(args.data)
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

    t_ckpt = torch.load(args.teacher, map_location="cpu", weights_only=True)
    t_preset = t_ckpt.get("preset", "medium")
    teacher = AilenNet.from_preset(t_preset)
    teacher.load_state_dict(t_ckpt["model"])
    if use_channels_last and t_preset != "transformer":
        teacher.eval().to(device, memory_format=torch.channels_last)
    else:
        teacher.eval().to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"Teacher loaded: {args.teacher} (preset={t_preset})")

    student = AilenNet.from_preset(args.preset)
    if args.resume:
        s_ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        student.load_state_dict(s_ckpt["model"])
        print(f"Student warm-started from {args.resume} (preset={args.preset})")
    else:
        print(f"Student initialized from scratch (preset={args.preset})")
    if use_channels_last:
        student.to(device, memory_format=torch.channels_last)
    else:
        student.to(device)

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

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.05)
    ema = ModelEMA(student, decay=args.ema_decay)

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    pt_path = weights_dir / f"{args.out_name}.pt"

    for epoch in range(1, args.epochs + 1):
        student.train()
        t0 = time.time()
        running_loss = 0.0
        seen = 0

        for step, (x, wdl, move_idx, move_prob) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last if use_channels_last else torch.contiguous_format)
            wdl = wdl.to(device, non_blocking=True)
            move_idx = move_idx.to(device, non_blocking=True)
            move_prob = move_prob.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _ = compute_distill_loss(
                student, teacher, x, wdl, move_idx, move_prob, args.alpha, args.temp, args.value_weight, use_bf16, args.surprise_power
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ema.update(student)

            bs = x.shape[0]
            running_loss += loss.item() * bs
            seen += bs

            if step % 200 == 0 or step == len(train_loader):
                dt = max(1e-3, time.time() - t0)
                print(
                    f"[ep {epoch}/{args.epochs} step {step}/{len(train_loader)}] "
                    f"distill_loss={running_loss/seen:.4f} speed={seen/dt:,.0f} pos/s",
                    flush=True,
                )

        # Validation on hard dataset targets (comparable with train.py)
        ema.apply_shadow(student)
        student.eval()
        val_sum = 0.0
        val_pol = 0.0
        val_wdl = 0.0
        val_n = 0
        with torch.no_grad():
            for x, wdl, move_idx, move_prob in val_loader:
                x = x.to(device, non_blocking=True, memory_format=torch.channels_last if use_channels_last else torch.contiguous_format)
                wdl = wdl.to(device, non_blocking=True)
                move_idx = move_idx.to(device, non_blocking=True)
                move_prob = move_prob.to(device, non_blocking=True)
                _, h_loss, p_loss, v_loss = compute_distill_loss(
                    student, teacher, x, wdl, move_idx, move_prob, args.alpha, args.temp, args.value_weight, use_bf16, 0.0
                )
                bs = x.shape[0]
                val_sum += h_loss * bs
                val_pol += p_loss * bs
                val_wdl += v_loss * bs
                val_n += bs

        val_loss = val_sum / max(1, val_n)
        print(
            f"--> Epoch {epoch} done: val_loss={val_loss:.4f} "
            f"(policy={val_pol/max(1,val_n):.4f}, wdl={val_wdl/max(1,val_n):.4f}, EMA={args.ema_decay > 0})",
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": student.state_dict(), "preset": args.preset, "val_loss": val_loss}, pt_path)
            print(f"    Saved best checkpoint to {pt_path}", flush=True)
        ema.restore(student)

    # Load best and export FP32 + FP16 ONNX
    best_ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    student.load_state_dict(best_ckpt["model"])
    onnx_fp32 = weights_dir / f"{args.out_name}.onnx"
    onnx_fp16 = weights_dir / f"{args.out_name}-fp16.onnx"
    export_model_onnx(student, onnx_fp32)
    export_fp16_onnx(student, onnx_fp16)
    print(f"Exported ONNX: {onnx_fp32} and {onnx_fp16}", flush=True)


if __name__ == "__main__":
    main()
