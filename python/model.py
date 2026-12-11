import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_PLANES = 20
POLICY_SIZE = 4168

AILEN_PRESETS = {
    "tiny": {"channels": 64, "blocks": 6, "head_dim": 32},
    "small": {"channels": 128, "blocks": 10, "head_dim": 48},
    "medium": {"channels": 192, "blocks": 15, "head_dim": 64},
    "large": {"channels": 256, "blocks": 21, "head_dim": 64},
    "huge": {"channels": 320, "blocks": 31, "head_dim": 64},
    "transformer": {"arch": "transformer", "d_model": 192, "layers": 8, "heads": 6, "mlp_dim": 512, "head_dim": 64},
}


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        pooled = x.mean(dim=(2, 3))
        scale_shift = self.fc2(F.silu(self.fc1(pooled)))
        scale, shift = scale_shift.split(c, dim=1)
        scale = torch.sigmoid(scale).view(b, c, 1, 1)
        shift = shift.view(b, c, 1, 1)
        return x * scale + shift


class ResSEBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.silu(x + out)


class AilenNet(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 6, head_dim: int = 32, in_planes: int = INPUT_PLANES):
        super().__init__()
        self.in_planes = in_planes
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        self.tower = nn.ModuleList([ResSEBlock(channels) for _ in range(blocks)])

        # Dense skip fusion of stem + mid + final trunk features
        self.dense_proj = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )

        # Factorized Policy head (Lc0-style attention over 64 from/to squares + underpromotion head)
        self.policy_from = nn.Conv2d(channels, head_dim, kernel_size=1)
        self.policy_to = nn.Conv2d(channels, head_dim, kernel_size=1)
        self.underpromo_conv = nn.Conv2d(channels, 9, kernel_size=1)

        # WDL Value head
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.value_fc1 = nn.Linear(16 * 64, 128)
        self.value_fc2 = nn.Linear(128, 3)

    @classmethod
    def from_preset(cls, name: str, in_planes: int = INPUT_PLANES) -> nn.Module:
        cfg = AILEN_PRESETS[name]
        if cfg.get("arch") == "transformer":
            return ChessformerNet(
                d_model=cfg["d_model"],
                layers=cfg["layers"],
                heads=cfg["heads"],
                mlp_dim=cfg["mlp_dim"],
                head_dim=cfg["head_dim"],
            )
        return cls(channels=cfg["channels"], blocks=cfg["blocks"], head_dim=cfg["head_dim"], in_planes=in_planes)

    def forward_logits(self, x: torch.Tensor):
        b = x.shape[0]
        s = self.stem(x)
        h = s
        mid_idx = len(self.tower) // 2 - 1
        mid_feat = s
        for idx, block in enumerate(self.tower):
            h = block(h)
            if idx == mid_idx:
                mid_feat = h

        fused = self.dense_proj(torch.cat([s, mid_feat, h], dim=1))

        # (B, head_dim, 8, 8) -> (B, 64, head_dim)
        q_from = self.policy_from(fused).flatten(2).transpose(1, 2)
        k_to = self.policy_to(fused).flatten(2).transpose(1, 2)
        move_logits = torch.bmm(q_from, k_to.transpose(1, 2)).reshape(b, 4096) * self.scale

        # Rank index 7 (8th rank in oriented board) -> 8 files * 9 underpromo slots = 72
        promo_rank = self.underpromo_conv(fused)[:, :, 7, :]
        underpromo_logits = promo_rank.transpose(1, 2).reshape(b, 72)

        policy_logits = torch.cat([move_logits, underpromo_logits], dim=1)

        v = self.value_conv(fused).flatten(1)
        v = F.silu(self.value_fc1(v))
        wdl_logits = self.value_fc2(v)
        return policy_logits, wdl_logits

    def forward(self, x: torch.Tensor):
        policy_logits, wdl_logits = self.forward_logits(x)
        wdl_probs = F.softmax(wdl_logits, dim=-1)
        return policy_logits, wdl_probs


class ChessformerBlock(nn.Module):
    """Pre-LN Transformer block with learnable 64x64 pairwise chess geometry bias."""

    def __init__(self, d_model: int, heads: int, mlp_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(1, heads, 64, 64))
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, 64, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, 64, D)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale + self.rel_bias
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, 64, -1)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.fc2(F.silu(self.fc1(h2)))
        return x


class ChessformerNet(nn.Module):
    """Global-attention Chess Transformer over 64 square tokens, compatible with Ailen ONNX/UCI."""

    def __init__(
        self,
        d_model: int = 192,
        layers: int = 8,
        heads: int = 6,
        mlp_dim: int = 512,
        head_dim: int = 64,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.in_proj = nn.Linear(INPUT_PLANES, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([ChessformerBlock(d_model, heads, mlp_dim) for _ in range(layers)])
        self.norm_out = nn.LayerNorm(d_model)

        self.policy_from = nn.Linear(d_model, head_dim)
        self.policy_to = nn.Linear(d_model, head_dim)
        self.underpromo_fc = nn.Linear(d_model, 9)

        self.value_proj = nn.Linear(d_model, 16)
        self.value_fc1 = nn.Linear(16 * 64, 128)
        self.value_fc2 = nn.Linear(128, 3)

    def forward_logits(self, x: torch.Tensor):
        b = x.shape[0]
        # (B, 20, 8, 8) -> (B, 64, 20)
        tokens = x.flatten(2).transpose(1, 2)
        h = self.in_proj(tokens) + self.pos_embed
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_out(h)

        q_from = self.policy_from(h)
        k_to = self.policy_to(h)
        move_logits = torch.bmm(q_from, k_to.transpose(1, 2)).reshape(b, 4096) * self.scale

        # Rank 7 in oriented board corresponds to tokens 56..64
        underpromo_logits = self.underpromo_fc(h[:, 56:64, :]).reshape(b, 72)
        policy_logits = torch.cat([move_logits, underpromo_logits], dim=1)

        v = F.silu(self.value_proj(h)).reshape(b, 16 * 64)
        v = F.silu(self.value_fc1(v))
        wdl_logits = self.value_fc2(v)
        return policy_logits, wdl_logits

    def forward(self, x: torch.Tensor):
        policy_logits, wdl_logits = self.forward_logits(x)
        wdl_probs = F.softmax(wdl_logits, dim=-1)
        return policy_logits, wdl_probs
