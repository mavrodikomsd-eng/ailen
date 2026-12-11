import argparse
import copy
import glob
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from encoding import (
    INPUT_PLANES,
    SHARD_V7_DTYPE,
    TOTAL_PLANES,
    flip_bb_horizontal,
    flip_move_indices_horizontal,
    unpack_planes_v7_batch,
)
from export_onnx import FP16Wrapper
from model import AilenNet
from train import ModelEMA


class ShardV7Dataset(Dataset):
    def __init__(self, shard_paths: list[Path], start_ratio: float, end_ratio: float, mirror_aug: bool = False):
        self.arrays = []
        self.cum_sizes = [0]
        self.mirror_aug = mirror_aug
        for p in shard_paths:
            arr = np.memmap(p, dtype=SHARD_V7_DTYPE, mode="r")
            n = len(arr)
            s = int(n * start_ratio)
            e = int(n * end_ratio)
            if e > s:
                self.arrays.append(arr[s:e])
                self.cum_sizes.append(self.cum_sizes[-1] + (e - s))

    def __len__(self) -> int:
        return self.cum_sizes[-1]

    def __getitem__(self, idx: int):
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
            np.array(rec["extra_bb"], copy=True),
        )


class CollateV7:
    def __init__(self, mirror_aug: bool):
        self.mirror_aug = mirror_aug
        self.rng = np.random.default_rng(1234)

    def __call__(self, batch):
        planes_bb = np.stack([b[0] for b in batch], axis=0)
        halfmove = np.array([b[1] for b in batch], dtype=np.uint8)
        wdl = np.stack([b[2] for b in batch], axis=0)
        move_idx = np.stack([b[3] for b in batch], axis=0).astype(np.int64)
        move_prob = np.stack([b[4] for b in batch], axis=0)
        extra_bb = np.stack([b[5] for b in batch], axis=0)

        if self.mirror_aug:
            no_castle = planes_bb[:, 12:16].sum(axis=1) == 0
            flip_mask = no_castle & (self.rng.random(len(batch)) < 0.5)
            if np.any(flip_mask):
                planes_bb[flip_mask, :12] = flip_bb_horizontal(planes_bb[flip_mask, :12])
                planes_bb[flip_mask, 16:17] = flip_bb_horizontal(planes_bb[flip_mask, 16:17])
                extra_bb[flip_mask] = flip_bb_horizontal(extra_bb[flip_mask])
                move_idx[flip_mask] = flip_move_indices_horizontal(move_idx[flip_mask])

        x = unpack_planes_v7_batch(planes_bb, halfmove, extra_bb)
        return (
            torch.from_numpy(x),
            torch.from_numpy(wdl),
            torch.from_numpy(move_idx),
            torch.from_numpy(move_prob),
        )


def surgery_expand_v6(v6_ckpt_path: Path) -> tuple[AilenNet, dict[str, torch.Tensor]]:
    ckpt = torch.load(v6_ckpt_path, map_location="cpu", weights_only=True)
    v6 = AilenNet.from_preset("medium", in_planes=INPUT_PLANES)
    v6.load_state_dict(ckpt["model"])
    v6.eval()

    v7 = AilenNet.from_preset("medium", in_planes=TOTAL_PLANES)
    v6_sd = v6.state_dict()
    v7_sd = v7.state_dict()
    for k in v7_sd:
        if k == "stem.0.weight":
            w = torch.zeros_like(v7_sd[k])
            w[:, :INPUT_PLANES, :, :] = v6_sd[k]
            v7_sd[k] = w
        else:
            v7_sd[k] = v6_sd[k].clone()
    v7.load_state_dict(v7_sd)
    v7.eval()

    # Verify exact identity on zero-padded 29-plane inputs
    with torch.no_grad():
        x20 = torch.randn(64, INPUT_PLANES, 8, 8)
        x29 = torch.zeros(64, TOTAL_PLANES, 8, 8)
        x29[:, :INPUT_PLANES] = x20
        p20, w20 = v6(x20)
        p29, w29 = v7(x29)
        diff = max((p20 - p29).abs().max().item(), (w20 - w29).abs().max().item())
        print(f"Surgery identity max diff: {diff:.2e}", flush=True)
        assert diff < 1e-4, f"Identity check failed: {diff}"

    return v7, {k: v.detach().clone() for k, v in v6_sd.items()}


def compute_loss(model, x, wdl, move_idx, move_prob, value_weight: float = 0.5):
    p_logits, w_logits = model.forward_logits(x)
    p_logits = p_logits.float()
    w_logits = w_logits.float()
    target_p = torch.zeros_like(p_logits)
    target_p.scatter_add_(1, move_idx, move_prob.float())
    p_loss = -(target_p * F.log_softmax(p_logits, dim=-1)).sum(dim=-1).mean()
    v_loss = -(wdl.float() * F.log_softmax(w_logits, dim=-1)).sum(dim=-1).mean()
    return p_loss + value_weight * v_loss, p_loss.item(), v_loss.item()


def export_v7_onnx(model: AilenNet, fp32_path: Path, fp16_path: Path):
    model_cpu = model.eval().to("cpu", memory_format=torch.contiguous_format)
    dummy = torch.randn(2, TOTAL_PLANES, 8, 8, dtype=torch.float32)
    for m, out_p in [(model_cpu, fp32_path), (FP16Wrapper(copy.deepcopy(model_cpu)).eval(), fp16_path)]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            m,
            dummy,
            str(out_p),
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
    print(f"Exported ONNX: {fp32_path} & {fp16_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train ailen-medium-v7 (29 planes) via v6 surgery")
    parser.add_argument("--v6-ckpt", type=str, default="weights/ailen-medium-v6.pt")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out-name", type=str, default="ailen-medium-v7")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--phase-a-epochs", type=int, default=1)
    parser.add_argument("--phase-b-epochs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    shard_paths = []
    for item in args.data:
        p = Path(item)
        if p.is_dir():
            shard_paths.extend(sorted(p.glob("*.bin")))
        else:
            shard_paths.extend(Path(g) for g in sorted(glob.glob(item)))
    if not shard_paths:
        raise SystemExit(f"No shards found in {args.data}")

    train_ds = ShardV7Dataset(shard_paths, 0.0, 0.96, mirror_aug=True)
    val_ds = ShardV7Dataset(shard_paths, 0.96, 1.0, mirror_aug=False)
    print(f"Loaded {len(shard_paths)} v7 shard(s): train={len(train_ds):,}, val={len(val_ds):,}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    model, anchor_sd = surgery_expand_v6(Path(args.v6_ckpt))
    model.to(device, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
    anchor_dev = {k: v.to(device) for k, v in anchor_sd.items()}

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=CollateV7(True),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=CollateV7(False),
        pin_memory=(device.type == "cuda"),
    )

    def eval_val(m):
        m.eval()
        tot_l = tot_p = tot_v = 0.0
        n = 0
        with torch.no_grad():
            for x, wdl, idx, prob in val_loader:
                x = x.to(device, non_blocking=True, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
                wdl = wdl.to(device, non_blocking=True)
                idx = idx.to(device, non_blocking=True)
                prob = prob.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    l, pl, vl = compute_loss(m, x, wdl, idx, prob)
                bs = x.shape[0]
                tot_l += l.item() * bs
                tot_p += pl * bs
                tot_v += vl * bs
                n += bs
        return tot_l / max(1, n), tot_p / max(1, n), tot_v / max(1, n)

    vl0, vp0, vv0 = eval_val(model)
    print(f"Baseline (v6 identity) val_loss={vl0:.4f} (p={vp0:.4f}, v={vv0:.4f})", flush=True)

    # Phase A: freeze everything except stem.0.weight, keep BN in eval
    for p in model.parameters():
        p.requires_grad_(False)
    model.stem[0].weight.requires_grad_(True)
    opt_a = torch.optim.AdamW([model.stem[0].weight], lr=8e-4, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_a, T_max=max(1, len(train_loader) * args.phase_a_epochs), eta_min=1e-4
    )

    for ep in range(1, args.phase_a_epochs + 1):
        model.eval()
        t0 = time.time()
        run_l = 0.0
        for step, (x, wdl, idx, prob) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
            wdl = wdl.to(device, non_blocking=True)
            idx = idx.to(device, non_blocking=True)
            prob = prob.to(device, non_blocking=True)
            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _, _ = compute_loss(model, x, wdl, idx, prob)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([model.stem[0].weight], 1.0)
            opt_a.step()
            sched_a.step()
            run_l += loss.item()
            if step % 200 == 0 or step == len(train_loader):
                sps = (step * args.batch_size) / max(1e-3, time.time() - t0)
                print(f"[Phase A ep {ep}/{args.phase_a_epochs} {step}/{len(train_loader)}] loss={run_l/step:.4f} {sps:.0f} pos/s", flush=True)
        vl, vp, vv = eval_val(model)
        print(f"Phase A ep {ep} val_loss={vl:.4f} (p={vp:.4f}, v={vv:.4f})", flush=True)

    # Phase B: unfreeze all, gentle lr + L2-SP toward v6 anchor + EMA
    for p in model.parameters():
        p.requires_grad_(True)
    opt_b = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.0, fused=(device.type == "cuda"))
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_b, T_max=max(1, len(train_loader) * args.phase_b_epochs), eta_min=2e-6
    )
    ema = ModelEMA(model, decay=0.999)
    l2_sp_lambda = 1e-4

    for ep in range(1, args.phase_b_epochs + 1):
        model.train()
        t0 = time.time()
        run_l = 0.0
        for step, (x, wdl, idx, prob) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
            wdl = wdl.to(device, non_blocking=True)
            idx = idx.to(device, non_blocking=True)
            prob = prob.to(device, non_blocking=True)
            opt_b.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, _, _ = compute_loss(model, x, wdl, idx, prob)
            # L2-SP regularization toward v6 weights
            l2_sp = torch.zeros((), device=device)
            for name, param in model.named_parameters():
                if name == "stem.0.weight":
                    l2_sp = l2_sp + ((param[:, :INPUT_PLANES] - anchor_dev[name]) ** 2).sum()
                elif name in anchor_dev:
                    l2_sp = l2_sp + ((param - anchor_dev[name]) ** 2).sum()
            total = loss + l2_sp_lambda * l2_sp
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_b.step()
            sched_b.step()
            ema.update(model)
            run_l += loss.item()
            if step % 200 == 0 or step == len(train_loader):
                sps = (step * args.batch_size) / max(1e-3, time.time() - t0)
                print(f"[Phase B ep {ep}/{args.phase_b_epochs} {step}/{len(train_loader)}] loss={run_l/step:.4f} {sps:.0f} pos/s", flush=True)

    # Apply EMA weights and recalibrate BatchNorm running stats
    ema.apply_shadow(model)
    saved_momenta = {}
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            saved_momenta[m] = m.momentum
            m.momentum = None
            m.reset_running_stats()
    model.train()
    with torch.no_grad():
        for step, (x, _, _, _) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                model.forward_logits(x)
            if step >= 100:
                break
    for m, mom in saved_momenta.items():
        m.momentum = mom

    vl, vp, vv = eval_val(model)
    print(f"After Phase B + BN recalibration val_loss={vl:.4f} (p={vp:.4f}, v={vv:.4f})", flush=True)

    # WDL temperature calibration on val set, folded into value_fc2
    model.eval()
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for x, wdl, _, _ in val_loader:
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, w_logits = model.forward_logits(x)
            all_logits.append(w_logits.float().cpu())
            all_targets.append(wdl.float())
    w_cat = torch.cat(all_logits, dim=0)
    t_cat = torch.cat(all_targets, dim=0)
    best_t = 1.0
    best_ce = float("inf")
    for cand in np.linspace(0.65, 1.50, 86):
        ce = -(t_cat * F.log_softmax(w_cat / float(cand), dim=-1)).sum(dim=-1).mean().item()
        if ce < best_ce:
            best_ce = ce
            best_t = float(cand)
    print(f"WDL calibration T={best_t:.3f} (val_wdl_ce={best_ce:.4f})", flush=True)
    with torch.no_grad():
        model.value_fc2.weight.div_(best_t)
        model.value_fc2.bias.div_(best_t)

    weights_dir = Path("weights")
    pt_path = weights_dir / f"{args.out_name}.pt"
    torch.save({"preset": "medium", "in_planes": TOTAL_PLANES, "model": model.state_dict()}, pt_path)
    export_v7_onnx(model, weights_dir / f"{args.out_name}.onnx", weights_dir / f"{args.out_name}-fp16.onnx")
    print(f"Saved {pt_path}", flush=True)


if __name__ == "__main__":
    main()
