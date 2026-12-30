"""纯 PyTorch 零外部依赖 DINOv3-ViT-S/16 实现与多尺度语义注入器。

严格对齐 timm/vit_small_patch16_dinov3.lvd1689m（embed_dim=384, depth=12, heads=6,
patch=16, 4 register tokens, LayerScale gamma_1/gamma_2, RoPE2D temperature=100.0）。
可在仅安装旧版 timm (如 cug_overlock 环境) 或无外网环境下直接加载 dinov3_vits16.pt。
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _gn(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rot_embed_half(x: torch.Tensor, sin_emb: torch.Tensor, cos_emb: torch.Tensor) -> torch.Tensor:
    return x * cos_emb + _rope_rotate_half(x) * sin_emb


def _make_dinov3_rope(
    height: int,
    width: int,
    head_dim: int,
    temperature: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """生成与 timm RotaryEmbeddingDinoV3 (normalize_coords='separate', rotate_half=True) 逐位一致的 (sin, cos)。"""
    coords_h = (torch.arange(0.5, height, device=device, dtype=torch.float32) / float(height)) * 2.0 - 1.0
    coords_w = (torch.arange(0.5, width, device=device, dtype=torch.float32) / float(width)) * 2.0 - 1.0
    grid_h, grid_w = torch.meshgrid(coords_h, coords_w, indexing='ij')
    coords = torch.stack([grid_h, grid_w], dim=-1).flatten(0, 1)  # (HW, 2)

    quarter = head_dim // 4
    periods = temperature ** (2.0 * torch.arange(quarter, device=device, dtype=torch.float32) / float(head_dim // 2))
    angles = 2.0 * math.pi * coords[:, :, None] / periods[None, None, :]  # (HW, 2, quarter)
    angles = angles.flatten(1).tile(2)  # (HW, head_dim)
    return torch.sin(angles).to(dtype), torch.cos(angles).to(dtype)


class _DinoV3PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 16, embed_dim: int = 384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        feat = self.proj(x)
        h, w = feat.shape[-2:]
        tokens = feat.flatten(2).transpose(1, 2)  # (B, HW, C)
        return tokens, h, w


class _DinoV3Attention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        num_prefix: int,
        sin_emb: torch.Tensor,
        cos_emb: torch.Tensor,
    ) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, H, N, D)

        # 仅对空间 patch tokens 施加 RoPE 2D，保留 CLS + register tokens 不旋转
        sin_b = sin_emb.to(q.dtype).unsqueeze(0).unsqueeze(0)
        cos_b = cos_emb.to(q.dtype).unsqueeze(0).unsqueeze(0)
        q_patch = _apply_rot_embed_half(q[:, :, num_prefix:, :], sin_b, cos_b)
        k_patch = _apply_rot_embed_half(k[:, :, num_prefix:, :], sin_b, cos_b)
        q = torch.cat([q[:, :, :num_prefix, :], q_patch], dim=2)
        k = torch.cat([k[:, :, :num_prefix, :], k_patch], dim=2)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        out = attn_out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _DinoV3Mlp(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _DinoV3Block(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = _DinoV3Attention(dim=dim, num_heads=num_heads)
        self.gamma_1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = _DinoV3Mlp(dim=dim, hidden_dim=int(dim * mlp_ratio))
        self.gamma_2 = nn.Parameter(torch.ones(dim))

    def forward(
        self,
        x: torch.Tensor,
        num_prefix: int,
        sin_emb: torch.Tensor,
        cos_emb: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.gamma_1 * self.attn(self.norm1(x), num_prefix, sin_emb, cos_emb)
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x


class DINOv3ViTS16(nn.Module):
    """官方 timm vit_small_patch16_dinov3.lvd1689m 的纯 PyTorch 零依赖实现。"""

    def __init__(
        self,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        patch_size: int = 16,
        num_reg_tokens: int = 4,
        rope_temperature: float = 100.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.num_reg_tokens = num_reg_tokens
        self.num_prefix_tokens = 1 + num_reg_tokens
        self.rope_temperature = rope_temperature

        self.patch_embed = _DinoV3PatchEmbed(patch_size=patch_size, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim))
        self.blocks = nn.ModuleList([_DinoV3Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-5)

    def load_weights(self, weight_path: str | Path) -> None:
        path = Path(weight_path)
        if path.suffix == '.safetensors':
            from safetensors.torch import load_file
            sd = load_file(str(path), device='cpu')
        else:
            sd = torch.load(str(path), map_location='cpu')
        if isinstance(sd, dict) and 'state_dict' in sd:
            sd = sd['state_dict']
        elif isinstance(sd, dict) and 'model' in sd:
            sd = sd['model']
        # 仅过滤分类头（若存在），确保其余 162 个张量严格匹配
        sd = {k: v for k, v in sd.items() if not k.startswith('head.') and not k.startswith('fc_norm.')}
        self.load_state_dict(sd, strict=True)

    def forward_intermediates(
        self,
        norm_rgb: torch.Tensor,
        indices: tuple[int, ...] = (5, 8, 11),
    ) -> list[torch.Tensor]:
        b = norm_rgb.shape[0]
        tokens, gh, gw = self.patch_embed(norm_rgb)
        prefix = torch.cat(
            [self.cls_token.expand(b, -1, -1), self.reg_token.expand(b, -1, -1)],
            dim=1,
        )
        x = torch.cat([prefix, tokens], dim=1)
        sin_emb, cos_emb = _make_dinov3_rope(
            gh,
            gw,
            head_dim=self.embed_dim // self.num_heads,
            temperature=self.rope_temperature,
            device=x.device,
            dtype=x.dtype,
        )

        target_set = set(indices)
        outputs: list[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x, self.num_prefix_tokens, sin_emb, cos_emb)
            if idx in target_set:
                patch_x = self.norm(x)[:, self.num_prefix_tokens :, :]
                fmap = patch_x.transpose(1, 2).reshape(b, self.embed_dim, gh, gw)
                outputs.append(fmap)
        return outputs


class FrozenDinoV3Adapter(nn.Module):
    """冻结 DINOv3-ViT-S/16 适配器：全程 no_grad 提取多层级语义特征与原生 L2 归一化特征。"""

    def __init__(
        self,
        weight_path: str | None = None,
        extract_layers: tuple[int, int, int] = (5, 8, 11),
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
    ):
        super().__init__()
        self.extract_layers = tuple(extract_layers)
        self.backbone = DINOv3ViTS16(embed_dim=embed_dim, depth=depth, num_heads=num_heads)
        if weight_path:
            self.backbone.load_weights(weight_path)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, norm_rgb: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        self.backbone.eval()
        feats = self.backbone.forward_intermediates(norm_rgb, indices=self.extract_layers)
        # 取末层单位归一化语义特征图 (B, 384, H/16, W/16)，供 O3 净化多原型余弦匹配使用
        dino_norm_s16 = F.normalize(feats[-1].float(), dim=1, eps=1e-6).to(feats[-1].dtype)
        return feats, dino_norm_s16


class _ScaleGateInjector(nn.Module):
    """单尺度零初始化空间-通道门控注入器：平滑融合冻结 DINO 语义与可训练 OverLoCK 特征。"""

    def __init__(self, ovl_channels: int, dino_channels: int):
        super().__init__()
        self.dino_proj = nn.Sequential(
            nn.Conv2d(dino_channels, ovl_channels, 1, bias=False),
            _gn(ovl_channels),
            nn.SiLU(inplace=True),
        )
        mid = max(32, min(128, ovl_channels // 2))
        self.gate_net = nn.Sequential(
            nn.Conv2d(ovl_channels * 2, mid, 3, padding=1, bias=False),
            _gn(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ovl_channels, 1),
            nn.Sigmoid(),
        )
        # 零初始化残差缩放，确保训练第 1 步完全不破坏 OverLoCK-T 预训练表征
        self.gamma = nn.Parameter(torch.zeros(1, ovl_channels, 1, 1))

    def forward(self, ovl_feat: torch.Tensor, dino_feat: torch.Tensor) -> torch.Tensor:
        if dino_feat.shape[-2:] != ovl_feat.shape[-2:]:
            dino_feat = F.interpolate(dino_feat, size=ovl_feat.shape[-2:], mode='bilinear', align_corners=False)
        d = self.dino_proj(dino_feat)
        g = self.gate_net(torch.cat([ovl_feat, d], dim=1))
        return ovl_feat + self.gamma * g * d


class DinoSemanticInjector(nn.Module):
    """D1 多尺度 DINO 语义注入器：向 OverLoCK-T 的 s8 / s16 / s32 注入冻结 DINOv3 多层语义。"""

    def __init__(self, ovl_s8_ch: int, ovl_s16_ch: int, ovl_s32_ch: int, dino_dim: int = 384):
        super().__init__()
        # s8 接入浅中层 (block 5), s16 接入中深层拼接 (block 8 + block 11), s32 接入末层 (block 11)
        self.inj_s8 = _ScaleGateInjector(ovl_s8_ch, dino_dim)
        self.inj_s16 = _ScaleGateInjector(ovl_s16_ch, dino_dim * 2)
        self.inj_s32 = _ScaleGateInjector(ovl_s32_ch, dino_dim)

    def forward(
        self,
        ovl_s8: torch.Tensor,
        ovl_s16: torch.Tensor,
        ovl_s32: torch.Tensor,
        dino_feats: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_low, d_mid, d_high = dino_feats
        out_s8 = self.inj_s8(ovl_s8, d_low)
        out_s16 = self.inj_s16(ovl_s16, torch.cat([d_mid, d_high], dim=1))
        out_s32 = self.inj_s32(ovl_s32, F.avg_pool2d(d_high, kernel_size=2, stride=2))
        return out_s8, out_s16, out_s32
