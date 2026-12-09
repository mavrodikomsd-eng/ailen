import argparse
from pathlib import Path
import torch
import torch.nn as nn

from model import AilenNet, AILEN_PRESETS, INPUT_PLANES


class FP16Wrapper(nn.Module):
    """Runs the heavy trunk in FP16 Tensor Cores while keeping policy/value heads in FP32 to avoid logit overflow."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.is_transformer = hasattr(inner, "blocks") and hasattr(inner, "in_proj")
        if self.is_transformer:
            self.inner.in_proj.half()
            self.inner.pos_embed = nn.Parameter(self.inner.pos_embed.half())
            self.inner.blocks.half()
            self.inner.norm_out.half()
        else:
            self.inner.stem.half()
            self.inner.tower.half()
            self.inner.dense_proj.half()

    def forward(self, x: torch.Tensor):
        b = x.shape[0]
        if self.is_transformer:
            tokens = x.half().flatten(2).transpose(1, 2)
            h = self.inner.in_proj(tokens) + self.inner.pos_embed
            for blk in self.inner.blocks:
                h = blk(h)
            h = self.inner.norm_out(h).float()

            q_from = self.inner.policy_from(h)
            k_to = self.inner.policy_to(h)
            move_logits = torch.bmm(q_from, k_to.transpose(1, 2)).reshape(b, 4096) * self.inner.scale
            underpromo_logits = self.inner.underpromo_fc(h[:, 56:64, :]).reshape(b, 72)
            policy_logits = torch.cat([move_logits, underpromo_logits], dim=1)

            v = torch.nn.functional.silu(self.inner.value_proj(h)).reshape(b, 16 * 64)
            v = torch.nn.functional.silu(self.inner.value_fc1(v))
            wdl_probs = torch.softmax(self.inner.value_fc2(v), dim=-1)
            return policy_logits, wdl_probs

        s = self.inner.stem(x.half())
        h = s
        mid_idx = len(self.inner.tower) // 2 - 1
        mid_feat = s
        for idx, block in enumerate(self.inner.tower):
            h = block(h)
            if idx == mid_idx:
                mid_feat = h
        fused = self.inner.dense_proj(torch.cat([s, mid_feat, h], dim=1)).float()

        q_from = self.inner.policy_from(fused).flatten(2).transpose(1, 2)
        k_to = self.inner.policy_to(fused).flatten(2).transpose(1, 2)
        move_logits = torch.bmm(q_from, k_to.transpose(1, 2)).reshape(b, 4096) * self.inner.scale
        promo_rank = self.inner.underpromo_conv(fused)[:, :, 7, :]
        underpromo_logits = promo_rank.transpose(1, 2).reshape(b, 72)
        policy_logits = torch.cat([move_logits, underpromo_logits], dim=1)

        v = self.inner.value_conv(fused).flatten(1)
        v = torch.nn.functional.silu(self.inner.value_fc1(v))
        wdl_probs = torch.softmax(self.inner.value_fc2(v), dim=-1)
        return policy_logits, wdl_probs


def main():
    parser = argparse.ArgumentParser(description="Export Ailen model to ONNX (FP32 or FP16)")
    parser.add_argument("--preset", choices=list(AILEN_PRESETS.keys()), default="tiny")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional .pt checkpoint to export")
    parser.add_argument("--out", type=str, default="weights/ailen-tiny-test.onnx")
    parser.add_argument("--fp16", action="store_true", help="Export weights and internal compute in FP16")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        preset = ckpt.get("preset", args.preset)
        model = AilenNet.from_preset(preset).eval()
        model.load_state_dict(ckpt["model"])
    else:
        preset = args.preset
        model = AilenNet.from_preset(preset).eval()

    params = sum(p.numel() for p in model.parameters())
    print(f"Preset '{preset}': {params:,} parameters (fp16={args.fp16})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(2, INPUT_PLANES, 8, 8, dtype=torch.float32)
    with torch.no_grad():
        if args.fp16:
            p32, w32 = model(dummy)
            export_mod = FP16Wrapper(model).eval()
            p16, w16 = export_mod(dummy)
            print(
                f"FP32 vs FP16 max diff -> policy: {(p32 - p16).abs().max().item():.5f}, "
                f"wdl: {(w32 - w16).abs().max().item():.5f}"
            )
        else:
            export_mod = model

    torch.onnx.export(
        export_mod,
        dummy,
        str(out_path),
        input_names=["board_planes"],
        output_names=["policy_logits", "wdl_probs"],
        dynamic_axes={
            "board_planes": {0: "batch"},
            "policy_logits": {0: "batch"},
            "wdl_probs": {0: "batch"},
        },
        opset_version=args.opset,
        dynamo=False,
        do_constant_folding=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX to {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
