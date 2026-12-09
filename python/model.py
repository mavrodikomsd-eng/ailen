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
    def __init__(self, channels: int = 64, blocks: int = 6, head_dim: int = 32):
        super().__init__()
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.stem = nn.Sequential(
            nn.Conv2d(INPUT_PLANES, channels, kernel_size=3, padding=1, bias=False),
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
    def from_preset(cls, name: str) -> "AilenNet":
        cfg = AILEN_PRESETS[name]
        return cls(channels=cfg["channels"], blocks=cfg["blocks"], head_dim=cfg["head_dim"])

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
