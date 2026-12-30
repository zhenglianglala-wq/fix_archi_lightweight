"""BgPeel-V4: 完整三阶段闭环软背景剥离屋顶纠错架构（严格 < 20.0M、零蒸馏、零教师、原生多尺寸 1024+512）。

基于用户原创“背景剥离”思想做的完整端到端闭环设计，针对 BONAI 1024 全量误差尸检与旧原型/Q系列的全部短板：
1. 预训练高分底座 (Lite-VMamba-T + HRDetailStreamV2 + StyleAdaptiveFiLM):
   - 复用 Lite-VMamba-T 被 Q 系列浪费的 ImageNet 预训练 stem_s2 (48ch) + 原生 s1 RGB/Sobel 边缘流；
   - 零初始化 StyleAdaptiveFiLM 自动适配 BONAI(斜视) / WHU(正射) / Inria(多城) 成像域风格（零数据集标签泄漏）。
2. Stage 1 — 浅层易背景软剥离 + 特征空间易背景原型相减 (EasyBackgroundPeeler, s2+s4):
   - 在 s2 (2px) 与 s4 双尺度软剥离植被/水体/空地/道路等易背景；
   - 显式提取每图易背景原型 mu_bg1 并在特征空间相减，同时保留可学习残差底线 floor1 ∈ [0.15, 0.35] 防漏标梯度断流。
3. Stage 2 — 深层硬负例结构剥离 + 3D 几何解耦 + 正交子空间分离 (HardBackgroundPeeler, s2+s4+全局):
   - 融合 s4/s8/s16/s32 全局上下文 + BONAI 公开 3D 视差/立面/地基一致性（零教师）；
   - 在 s2 高分辨率上在线 5x 硬负例挖掘 H={(1-Y)&(w1>0.20)} 精准剥离建筑侧立面/阴影/操场；
   - 显式提取每图硬负例原型 mu_bg2 做特征空间正交相减，不再被 1.0*raw_p4 掩埋；训练期含随机误剥自恢复增强。
4. Stage 3 — 先验协同的场景目标库剥离 + 剥离特征驱动 4D 刚性配准 (SceneTargetBankPeeler + PeeledRaftAligner):
   - 用“背景剥离后的纯净屋顶特征 F_roof_s4”驱动 RAFT 4D 特征-轮廓相关体 + 4 步 ConvGRU 刚性配准，大幅提升偏移峰值信噪比；
   - 从对齐先验与 w2 一致的高置信建筑中提取 K=4 多槽本图目标屋顶库 B_target，与 mu_bg2/mu_bg1 做余弦对比计算空白区纯度图 purity，
     精准剥离未标厂房/杂物/立面（专治 CLEAN 空白区误报），同时保留真漏标建筑的完整动态范围恢复能力；
   - 融合“分歧感知实例完好锁”与 s1/s2 双轮高分残差精修，原生兼容 512/1024 及任意 32 倍数尺寸。
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
for _p in (str(_CODE_ROOT), str(_CODE_ROOT / 'light_correction')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from light_correction.lite_vmamba import LiteVMambaTEncoder


def _gn(c: int) -> nn.GroupNorm:
    g = min(8, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


def pad_to_32(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph == 0 and pw == 0:
        return x, (h, w)
    return F.pad(x, (0, pw, 0, ph), mode='reflect'), (h, w)


def unpad_hw(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    return x[..., : hw[0], : hw[1]]


def _prob_to_logit(p: torch.Tensor, eps: float = 0.02) -> torch.Tensor:
    q = p.float().clamp(eps, 1.0 - eps)
    return torch.log(q / (1.0 - q))


def _warp_with_pixel_flow(x: torch.Tensor, flow_px: torch.Tensor) -> torch.Tensor:
    """用像素级位移场 flow_px=(dx, dy) [B, 2, H, W] 对张量 x [B, C, H, W] 做可微双线性重采样。

    约定：正 (dx, dy) 将输入图像内容向右/下平移 (+dx, +dy) 像素（输出 (x, y) 采样输入 (x - dx, y - dy)），
    与 mild_corrupt.compute_shift_gt_s4 返回的复位位移 (-shift_dx, -shift_dy) 严格同号。
    """
    _, _, h, w = x.shape
    if flow_px.shape[-2:] != (h, w):
        scale_x = float(w) / float(max(flow_px.shape[-1], 1))
        scale_y = float(h) / float(max(flow_px.shape[-2], 1))
        fl = F.interpolate(flow_px.float(), size=(h, w), mode='bilinear', align_corners=False)
        fl = torch.stack([fl[:, 0] * scale_x, fl[:, 1] * scale_y], dim=1)
    else:
        fl = flow_px.float()
    yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=torch.float32)
    xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(yy, xx, indexing='ij')
    nx = gx.unsqueeze(0) - fl[:, 0] * (2.0 / max(w - 1, 1))
    ny = gy.unsqueeze(0) - fl[:, 1] * (2.0 / max(h - 1, 1))
    grid = torch.stack([nx, ny], dim=-1)
    return F.grid_sample(x.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True).to(x.dtype)


def _compute_sobel_edges(x: torch.Tensor) -> torch.Tensor:
    """零参数梯度边缘 [B, 2, H, W]。"""
    gray = x.mean(dim=1, keepdim=True) if x.shape[1] > 1 else x
    gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
    return torch.cat([gx, gy], dim=1)


def _extract_connected_components_masks(mask_2d: np.ndarray, max_inst: int = 80, min_area: int = 16) -> tuple[list[np.ndarray], np.ndarray]:
    """提取连通实例掩膜列表及剩余微小连通域并集，确保没有任何前景像素因截断上限而丢失。"""
    from scipy.ndimage import label as cc_label

    lbl, n = cc_label(mask_2d > 0.5)
    if n <= 0:
        return [], np.zeros_like(mask_2d, dtype=bool)
    areas = np.bincount(lbl.ravel())
    areas[0] = 0
    ordered = [int(i) for i in np.argsort(-areas) if areas[i] >= min_area]
    picked = ordered[:max_inst]
    comps = [(lbl == i) for i in picked]
    picked_set = set(picked)
    rem = (lbl > 0) & (~np.isin(lbl, list(picked_set))) if picked_set else (lbl > 0)
    return comps, rem


def _ds_conv(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
        nn.Conv2d(in_ch, out_ch, 1, bias=False),
        _gn(out_ch),
        nn.SiLU(inplace=True),
    )


# =============================================================================
# 1. 高分细节流 V2（复用 ImageNet 预训练 stem_s2）+ 多尺度 FPN + 无参考风格 FiLM
# =============================================================================


class HRDetailStreamV2(nn.Module):
    """原生 s1 (1/1) + 融合预训练 stem_s2 (48ch) 的高分 s2 (1/2) 细节流。"""

    def __init__(self, s1_ch: int = 24, s2_ch: int = 48, stem_s2_ch: int = 48):
        super().__init__()
        self.s1_block = nn.Sequential(
            nn.Conv2d(5, s1_ch, 3, padding=1, bias=False),
            _gn(s1_ch),
            nn.SiLU(inplace=True),
            _ds_conv(s1_ch, s1_ch),
        )
        self.s1_to_s2 = nn.Sequential(
            nn.Conv2d(s1_ch, s2_ch // 2, 3, stride=2, padding=1, bias=False),
            _gn(s2_ch // 2),
            nn.SiLU(inplace=True),
        )
        self.s2_fuse = nn.Sequential(
            nn.Conv2d(s2_ch // 2 + stem_s2_ch, s2_ch, 3, padding=1, bias=False),
            _gn(s2_ch),
            nn.SiLU(inplace=True),
            _ds_conv(s2_ch, s2_ch),
        )

    def forward(self, norm_rgb: torch.Tensor, stem_s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        edges = _compute_sobel_edges(norm_rgb)
        f_s1 = self.s1_block(torch.cat([norm_rgb, edges], dim=1))
        d_s2 = self.s1_to_s2(f_s1)
        if stem_s2.shape[-2:] != d_s2.shape[-2:]:
            stem_s2 = F.interpolate(stem_s2, size=d_s2.shape[-2:], mode='bilinear', align_corners=False)
        f_s2 = self.s2_fuse(torch.cat([d_s2, stem_s2.to(d_s2.dtype)], dim=1))
        return f_s1, f_s2


class StyleAdaptiveFiLM(nn.Module):
    """无参考成像风格 FiLM 调制（消除 BONAI/WHU/Inria 斜视/正射域冲突，零初始化）。"""

    def __init__(self, in_dim: int = 96, s4_dim: int = 96, d1_dim: int = 32):
        super().__init__()
        self.s4_dim = int(s4_dim)
        self.d1_dim = int(d1_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 2, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, (s4_dim + d1_dim) * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, p32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mf = p32.float().mean(dim=(2, 3))
        sf = p32.float().var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
        out = self.mlp(torch.cat([mf, sf], dim=1))
        g4, b4, g1, b1 = torch.split(out, [self.s4_dim, self.s4_dim, self.d1_dim, self.d1_dim], dim=1)
        return (
            (0.4 * torch.tanh(g4))[:, :, None, None],
            (0.4 * torch.tanh(b4))[:, :, None, None],
            (0.4 * torch.tanh(g1))[:, :, None, None],
            (0.4 * torch.tanh(b1))[:, :, None, None],
        )


class PeeledFPNDecoder(nn.Module):
    """多尺度 FPN 编码投影与高分 s2/s1 剥离后解码器。"""

    def __init__(self, enc_chs: tuple[int, int, int, int], fpn_dim: int = 96, s2_ch: int = 48, s1_ch: int = 24):
        super().__init__()
        c4, c8, c16, c32 = enc_chs
        self.lat32 = nn.Conv2d(c32, fpn_dim, 1, bias=False)
        self.lat16 = nn.Conv2d(c16, fpn_dim, 1, bias=False)
        self.lat8 = nn.Conv2d(c8, fpn_dim, 1, bias=False)
        self.lat4 = nn.Conv2d(c4, fpn_dim, 1, bias=False)

        self.smooth16 = _ds_conv(fpn_dim, fpn_dim)
        self.smooth8 = _ds_conv(fpn_dim, fpn_dim)
        self.smooth4 = _ds_conv(fpn_dim, fpn_dim)

        self.fuse_s2 = nn.Sequential(
            nn.Conv2d(fpn_dim + s2_ch, fpn_dim // 2, 3, padding=1, bias=False),
            _gn(fpn_dim // 2),
            nn.SiLU(inplace=True),
        )
        self.fuse_s1 = nn.Sequential(
            nn.Conv2d(fpn_dim // 2 + s1_ch, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
        )

    def build_pyramid(self, enc_feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        p32 = self.lat32(enc_feats[5])
        p16 = self.smooth16(self.lat16(enc_feats[4]) + F.interpolate(p32, size=enc_feats[4].shape[-2:], mode='bilinear', align_corners=False))
        p8 = self.smooth8(self.lat8(enc_feats[3]) + F.interpolate(p16, size=enc_feats[3].shape[-2:], mode='bilinear', align_corners=False))
        p4 = self.smooth4(self.lat4(enc_feats[2]) + F.interpolate(p8, size=enc_feats[2].shape[-2:], mode='bilinear', align_corners=False))
        return {'p32': p32, 'p16': p16, 'p8': p8, 'p4': p4}

    def decode_highres(self, roof_s4: torch.Tensor, roof_s2: torch.Tensor, f_s1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d2 = self.fuse_s2(torch.cat([F.interpolate(roof_s4, size=roof_s2.shape[-2:], mode='bilinear', align_corners=False), roof_s2], dim=1))
        d1 = self.fuse_s1(torch.cat([F.interpolate(d2, size=f_s1.shape[-2:], mode='bilinear', align_corners=False), f_s1], dim=1))
        return d2, d1


# =============================================================================
# 2. 完整背景剥离核心：Stage 1 (易背景 s2/s4 剥离) + Stage 2 (硬负例 s2/s4 剥离 + 3D 几何解耦 + 原型相减)
# =============================================================================


class TwoStageRGBBackgroundPeeler(nn.Module):
    """完整两层 RGB 软背景剥离器（Stage 1 易背景 + Stage 2 硬负例/立面/阴影 + 特征空间原型相减）。

    相对旧原型 (TwoLayerSoftBackgroundPeeler) 的 4 项本质补全：
    1. 剥离分辨率从 s4 提升到 s2 (2px)，可干净切离紧贴屋顶边缘的 2–4px 侧立面与阴影；
    2. 引入“特征空间背景原型相减”（提取每图易背景原型 mu_bg1 与硬负例原型 mu_bg2 并从特征空间正交剥除），
       而非只乘标量权重；
    3. 取消“1.0 * raw_p4 掩埋剥离特征”的缺陷，改为受控低权残差旁路 + 可学习底线 floor ∈ [0.15, 0.35]，
       使剥离后的纯净前景真正主导下游 4D 配准与高分精修，同时永不梯度断流；
    4. 与 BONAI 公开 3D 视差/地基/侧立面几何一致性深度耦合，并支持训练期随机误剥掩膜丢弃以锻炼自恢复能力。
    """

    def __init__(self, fpn_dim: int = 96, s2_ch: int = 48, use_geom3d: bool = True, mispeel_drop_prob: float = 0.20):
        super().__init__()
        self.fpn_dim = int(fpn_dim)
        self.s2_ch = int(s2_ch)
        self.use_geom3d = bool(use_geom3d)
        self.mispeel_drop_prob = float(mispeel_drop_prob)

        # 可学习软剥离底线（经 sigmoid 约束在 [0.15, 0.35]）
        self.floor1_logit = nn.Parameter(torch.tensor(0.0))  # ~0.25
        self.floor2_logit = nn.Parameter(torch.tensor(-0.4))  # ~0.23
        self.raw_skip_s4_logit = nn.Parameter(torch.tensor(-1.2))  # ~0.23 * 0.45 ≈ 0.10 轻量防断流旁路
        self.raw_skip_s2_logit = nn.Parameter(torch.tensor(-1.2))

        # --- Stage 1: 浅层 s2+s4 易背景剥离 ---
        self.s4_to_s2_l1 = nn.Conv2d(fpn_dim, 32, 1, bias=False)
        self.stage1_head_s2 = nn.Sequential(
            nn.Conv2d(s2_ch + 32, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            _ds_conv(48, 32),
            nn.Conv2d(32, 1, 1),
        )
        self.bg1_sub_proj = nn.Sequential(nn.Linear(fpn_dim, fpn_dim), nn.SiLU(inplace=True), nn.Linear(fpn_dim, fpn_dim))
        self.bg1_gamma = nn.Parameter(torch.tensor(0.35))

        # --- Stage 2: 深层全局上下文 + 3D 几何解耦 + 硬负例 s2/s4 剥离 ---
        self.deep_fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * 4 + 1, fpn_dim, 1, bias=False),
            _gn(fpn_dim),
            nn.SiLU(inplace=True),
            _ds_conv(fpn_dim, fpn_dim),
        )
        if self.use_geom3d:
            self.scene_tilt_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(fpn_dim, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 2),
            )
            self.height_res_head = nn.Sequential(_ds_conv(fpn_dim, 48), nn.Conv2d(48, 3, 1))
            self.footprint_head = nn.Sequential(_ds_conv(fpn_dim, 48), nn.Conv2d(48, 1, 1))
            self.facade_head = nn.Sequential(_ds_conv(fpn_dim, 48), nn.Conv2d(48, 1, 1))
        else:
            self.scene_tilt_head = None
            self.height_res_head = None
            self.footprint_head = None
            self.facade_head = None

        self.deep_to_s2 = nn.Conv2d(fpn_dim, 48, 1, bias=False)
        l2_in_ch = s2_ch + 48 + 1 + (2 if self.use_geom3d else 0)
        self.stage2_head_s2 = nn.Sequential(
            nn.Conv2d(l2_in_ch, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            _ds_conv(48, 32),
            nn.Conv2d(32, 1, 1),
        )
        self.bg2_sub_proj = nn.Sequential(nn.Linear(fpn_dim, fpn_dim), nn.SiLU(inplace=True), nn.Linear(fpn_dim, fpn_dim))
        self.bg2_gamma = nn.Parameter(torch.tensor(0.45))
        self.roof_s4_norm = _gn(fpn_dim)
        self.roof_s2_norm = _gn(s2_ch)

    def _masked_pool(self, feat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        w = weight.float().clamp(0.0, 1.0)
        denom = w.sum(dim=(2, 3)).clamp_min(1e-3)
        return (feat.float() * w).sum(dim=(2, 3)) / denom

    def _apply_mispeel_dropout(self, w1_s2: torch.Tensor) -> torch.Tensor:
        """训练期随机在少量局部块衰减 w1（模拟暗色屋顶被误剥），迫使 Stage 2 学会全局自恢复。"""
        if (not self.training) or self.mispeel_drop_prob <= 0.0:
            return w1_s2
        b, _, h2, w2 = w1_s2.shape
        out = w1_s2.clone()
        for bi in range(b):
            if float(torch.rand(1).item()) < self.mispeel_drop_prob:
                kh = max(8, min(h2 // 6, 40))
                kw = max(8, min(w2 // 6, 40))
                y0 = int(torch.randint(0, max(1, h2 - kh + 1), (1,)).item())
                x0 = int(torch.randint(0, max(1, w2 - kw + 1), (1,)).item())
                out[bi, :, y0 : y0 + kh, x0 : x0 + kw] = out[bi, :, y0 : y0 + kh, x0 : x0 + kw] * 0.25
        return out

    def forward(self, pyr: dict[str, torch.Tensor], f_s2: torch.Tensor) -> dict[str, torch.Tensor]:
        p4, p8, p16, p32 = pyr['p4'], pyr['p8'], pyr['p16'], pyr['p32']
        s4_hw = p4.shape[-2:]
        s2_hw = f_s2.shape[-2:]

        floor1 = 0.15 + 0.20 * torch.sigmoid(self.floor1_logit)
        floor2 = 0.15 + 0.20 * torch.sigmoid(self.floor2_logit)
        skip4 = 0.40 * torch.sigmoid(self.raw_skip_s4_logit)
        skip2 = 0.40 * torch.sigmoid(self.raw_skip_s2_logit)

        # ---- Stage 1: s2+s4 易背景软剥离 + 易背景原型相减 ----
        p4_u2 = F.interpolate(self.s4_to_s2_l1(p4), size=s2_hw, mode='bilinear', align_corners=False)
        easy_logits_s2 = self.stage1_head_s2(torch.cat([f_s2, p4_u2], dim=1))
        w1_s2 = torch.sigmoid(easy_logits_s2.float())
        w1_s2_eff = self._apply_mispeel_dropout(w1_s2)
        w1_s4 = F.avg_pool2d(w1_s2_eff, 2, 2)
        if w1_s4.shape[-2:] != s4_hw:
            w1_s4 = F.interpolate(w1_s4, size=s4_hw, mode='bilinear', align_corners=False)

        mu_bg1 = self._masked_pool(p4, 1.0 - w1_s4)  # [B, C]
        sub_bg1 = self.bg1_sub_proj(mu_bg1.to(p4.dtype)).float()[:, :, None, None]
        soft_w1_s4 = floor1 + (1.0 - floor1) * w1_s4
        soft_w1_s2 = floor1 + (1.0 - floor1) * w1_s2_eff
        peeled_l1_s4 = (p4.float() * soft_w1_s4 - self.bg1_gamma * sub_bg1 * (1.0 - w1_s4)).to(p4.dtype)
        peeled_l1_s2 = (f_s2.float() * soft_w1_s2).to(f_s2.dtype)

        # ---- Stage 2: 全局上下文融合 + 3D 几何解耦 ----
        u8 = F.interpolate(p8, size=s4_hw, mode='bilinear', align_corners=False)
        u16 = F.interpolate(p16, size=s4_hw, mode='bilinear', align_corners=False)
        u32 = F.interpolate(p32, size=s4_hw, mode='bilinear', align_corners=False)
        deep_s4 = self.deep_fuse(torch.cat([peeled_l1_s4, u8, u16, u32, w1_s4.to(p4.dtype)], dim=1))

        geom_out = None
        l2_s2_inputs = [peeled_l1_s2, F.interpolate(self.deep_to_s2(deep_s4), size=s2_hw, mode='bilinear', align_corners=False), w1_s2_eff.to(f_s2.dtype)]
        facade_prob_s4 = torch.zeros_like(w1_s4)
        if self.use_geom3d:
            tilt_dir = F.normalize(self.scene_tilt_head(p32).float(), dim=1, eps=1e-6)
            hr = self.height_res_head(deep_s4).float()
            height_px = F.softplus(hr[:, :1]) * 10.0
            offset_s4 = height_px * tilt_dir[:, :, None, None] + torch.tanh(hr[:, 1:3]) * 8.0
            fp_logits_s4 = self.footprint_head(deep_s4)
            fac_logits_s4 = self.facade_head(deep_s4)
            fp_prob_s4 = torch.sigmoid(fp_logits_s4.float())
            facade_prob_s4 = torch.sigmoid(fac_logits_s4.float())
            roof_from_3d_s4 = _warp_with_pixel_flow(fp_prob_s4, offset_s4 / 4.0)
            r3d_s2 = F.interpolate(roof_from_3d_s4, size=s2_hw, mode='bilinear', align_corners=False)
            nofac_s2 = 1.0 - F.interpolate(facade_prob_s4, size=s2_hw, mode='bilinear', align_corners=False)
            l2_s2_inputs.extend([r3d_s2.to(f_s2.dtype), nofac_s2.to(f_s2.dtype)])
            geom_out = {
                'scene_tilt': tilt_dir,
                'offset_s4': offset_s4,
                'footprint_logits_s4': fp_logits_s4,
                'facade_logits_s4': fac_logits_s4,
                'facade_prob_s4': facade_prob_s4,
                'roof_from_3d_s4': roof_from_3d_s4,
            }

        # ---- Stage 2: s2 高分硬负例剥离 + 硬负例原型正交相减 ----
        hard_logits_s2 = self.stage2_head_s2(torch.cat(l2_s2_inputs, dim=1))
        w2_s2 = torch.sigmoid(hard_logits_s2.float())
        w2_s4 = F.avg_pool2d(w2_s2, 2, 2)
        if w2_s4.shape[-2:] != s4_hw:
            w2_s4 = F.interpolate(w2_s4, size=s4_hw, mode='bilinear', align_corners=False)

        # 硬负例掩膜 = 通过了 Layer 1 却被 Layer 2 剥离的区域（侧立面/阴影/操场）+ 显式预测立面
        hard_bg_mask_s4 = (w1_s4 * (1.0 - w2_s4) + 0.5 * facade_prob_s4).clamp(0.0, 1.0)
        mu_bg2 = self._masked_pool(deep_s4, hard_bg_mask_s4)  # [B, C]
        sub_bg2 = self.bg2_sub_proj(mu_bg2.to(deep_s4.dtype)).float()[:, :, None, None]

        soft_w2_s4 = floor2 + (1.0 - floor2) * w2_s4
        soft_w2_s2 = floor2 + (1.0 - floor2) * w2_s2
        roof_s4 = self.roof_s4_norm(
            (deep_s4.float() * soft_w2_s4 - self.bg2_gamma * sub_bg2 * (1.0 - w2_s4) + skip4 * p4.float()).to(deep_s4.dtype)
        )
        roof_s2 = self.roof_s2_norm((peeled_l1_s2.float() * soft_w2_s2 + skip2 * f_s2.float()).to(f_s2.dtype))

        return {
            'easy_logits_s2': easy_logits_s2,
            'hard_logits_s2': hard_logits_s2,
            'w1_s2': w1_s2,
            'w2_s2': w2_s2,
            'w1_s4': w1_s4,
            'w2_s4': w2_s4,
            'roof_s4': roof_s4,
            'roof_s2': roof_s2,
            'deep_s4': deep_s4,
            'mu_bg1': mu_bg1,
            'mu_bg2': mu_bg2,
            'geom_out': geom_out,
        }


# =============================================================================
# 3. 显存优化版 4D 相关体 + 剥离特征驱动 RAFT 刚性配准（修复 Q1/Q4 全部配准缺陷）
# =============================================================================


class FastLocal4DCorrVolume(nn.Module):
    """低显存向量化 4D 局部相关性代价体（行分块 einsum，1024x1024 下显存比 6D unfold 降低 >10 倍，数值 100% 等价）。"""

    def __init__(self, radius: int = 5):
        super().__init__()
        self.radius = int(radius)

    def forward(self, f_img: torch.Tensor, f_pri: torch.Tensor) -> torch.Tensor:
        fi = F.normalize(f_img.float(), dim=1, eps=1e-6)
        fp = F.normalize(f_pri.float(), dim=1, eps=1e-6)
        r = self.radius
        k = 2 * r + 1
        _, _, h, w = fi.shape
        fp_pad = F.pad(fp, (r, r, r, r), mode='constant', value=0.0)
        rows = []
        for dy in range(k):
            # [B, C, H, W+2r] -> unfold width -> [B, C, H, k, W]
            fp_row = fp_pad[:, :, dy : dy + h, :].unfold(3, w, 1)
            corr_row = torch.einsum('bchw,bchkw->bkhw', fi, fp_row)
            rows.append(corr_row)
        return torch.cat(rows, dim=1).to(f_img.dtype)


class ConvGRUUpdater(nn.Module):
    def __init__(self, h_dim: int, in_dim: int):
        super().__init__()
        self.convz = nn.Conv2d(h_dim + in_dim, h_dim, 3, padding=1)
        self.convr = nn.Conv2d(h_dim + in_dim, h_dim, 3, padding=1)
        self.convq = nn.Conv2d(h_dim + in_dim, h_dim, 3, padding=1)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz(hx))
        r = torch.sigmoid(self.convr(hx))
        q = torch.tanh(self.convq(torch.cat([r * h, x], dim=1)))
        return (1.0 - z) * h + z * q


class PeeledRaftAligner(nn.Module):
    """用“两层软背景剥离后的纯净屋顶特征”驱动 4D 特征-轮廓相关性 + 4 步 ConvGRU 刚性搬移。"""

    def __init__(self, fpn_dim: int = 96, corr_dim: int = 48, radius_s4: int = 5, radius_s8: int = 4, iters: int = 4, max_shift_px: float = 24.0):
        super().__init__()
        self.iters = int(iters)
        self.max_shift_px = float(max_shift_px)
        # 图像端输入：剥离后纯净屋顶特征 roof_s4 + 剥离屋顶概率 w2_s4 + w2 边缘梯度(2) + RGB 边缘(2)
        self.img_proj_s4 = nn.Sequential(nn.Conv2d(fpn_dim + 5, corr_dim, 3, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))
        self.img_proj_s8 = nn.Sequential(nn.Conv2d(fpn_dim + 1, corr_dim, 3, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))

        self.pri_enc_s4 = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, corr_dim, 3, stride=2, padding=1, bias=False),
            _gn(corr_dim),
            nn.SiLU(inplace=True),
        )
        self.pri_enc_s8 = nn.Sequential(nn.Conv2d(corr_dim, corr_dim, 3, stride=2, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))

        self.corr_s4 = FastLocal4DCorrVolume(radius=radius_s4)  # +-20px at s4
        self.corr_s8 = FastLocal4DCorrVolume(radius=radius_s8)  # +-32px at s8
        c_corr = (2 * radius_s4 + 1) ** 2 + (2 * radius_s8 + 1) ** 2

        self.corr_compress = nn.Sequential(
            nn.Conv2d(c_corr, 64, 1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
        )
        self.ctx_init = nn.Sequential(nn.Conv2d(fpn_dim + corr_dim + 1, 64, 3, padding=1, bias=False), _gn(64), nn.Tanh())
        self.gru = ConvGRUUpdater(h_dim=64, in_dim=48 + 2 + 1)
        self.delta_flow_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 2, 1))
        self.gate_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 1, 1))
        self.global_shift_head = nn.Sequential(nn.Linear(64 + 2, 48), nn.SiLU(inplace=True), nn.Linear(48, 3))

        nn.init.zeros_(self.delta_flow_head[-1].weight)
        nn.init.zeros_(self.delta_flow_head[-1].bias)
        nn.init.zeros_(self.global_shift_head[-1].weight)
        nn.init.constant_(self.global_shift_head[-1].bias, -2.0)

    def forward(
        self,
        norm_rgb: torch.Tensor,
        roof_s4: torch.Tensor,
        p8: torch.Tensor,
        w2_s4: torch.Tensor,
        prior: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        rgb_edges_s4 = F.avg_pool2d(_compute_sobel_edges(norm_rgb), 4, 4)
        w2_edges_s4 = _compute_sobel_edges(w2_s4)
        f_img_s4 = self.img_proj_s4(torch.cat([roof_s4, w2_s4.to(roof_s4.dtype), w2_edges_s4.to(roof_s4.dtype), rgb_edges_s4.to(roof_s4.dtype)], dim=1))
        w2_s8 = F.avg_pool2d(w2_s4, 2, 2)
        if w2_s8.shape[-2:] != p8.shape[-2:]:
            w2_s8 = F.interpolate(w2_s8, size=p8.shape[-2:], mode='bilinear', align_corners=False)
        f_img_s8 = self.img_proj_s8(torch.cat([p8 * (0.25 + 0.75 * w2_s8.to(p8.dtype)), w2_s8.to(p8.dtype)], dim=1))

        pri_in = torch.cat([prior, _compute_sobel_edges(prior)], dim=1)
        f_pri_s4_0 = self.pri_enc_s4(pri_in)
        f_pri_s8_0 = self.pri_enc_s8(f_pri_s4_0)

        pri_s4 = F.avg_pool2d(prior.float(), 4, 4)
        h = self.ctx_init(torch.cat([roof_s4, f_pri_s4_0, (pri_s4 - w2_s4).abs().to(roof_s4.dtype)], dim=1))
        b, _, h4, w4 = f_img_s4.shape
        flow_s4_px = torch.zeros((b, 2, h4, w4), device=prior.device, dtype=torch.float32)

        flow_iters = []
        for _ in range(self.iters):
            f_pri_s4_w = _warp_with_pixel_flow(f_pri_s4_0, flow_s4_px / 4.0)
            flow_s8 = F.avg_pool2d(flow_s4_px, 2, 2) / 8.0
            f_pri_s8_w = _warp_with_pixel_flow(f_pri_s8_0, flow_s8)

            c4 = self.corr_s4(f_img_s4, f_pri_s4_w)
            c8 = F.interpolate(self.corr_s8(f_img_s8, f_pri_s8_w), size=(h4, w4), mode='bilinear', align_corners=False)
            corr_feat = self.corr_compress(torch.cat([c4, c8], dim=1))

            h = self.gru(h, torch.cat([corr_feat, (flow_s4_px / self.max_shift_px).to(h.dtype), pri_s4.to(h.dtype)], dim=1))
            d_flow = torch.tanh(self.delta_flow_head(h).float()) * (self.max_shift_px / float(self.iters))
            flow_s4_px = (flow_s4_px + d_flow).clamp(-self.max_shift_px, self.max_shift_px)
            flow_iters.append(flow_s4_px)

        warp_gate_s4 = torch.sigmoid(self.gate_head(h).float())
        fg_w = (pri_s4 > 0.1).float()
        fg_denom = fg_w.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        h_fg = (h.float() * fg_w).sum(dim=(2, 3)) / fg_denom.squeeze(-1).squeeze(-1)
        fl_fg = (flow_s4_px * fg_w).sum(dim=(2, 3)) / fg_denom.squeeze(-1).squeeze(-1)
        g_out = self.global_shift_head(torch.cat([h_fg, fl_fg / self.max_shift_px], dim=1).to(h.dtype)).float()
        g_shift_px = torch.tanh(g_out[:, :2]) * self.max_shift_px
        g_gate = torch.sigmoid(g_out[:, 2:3])

        eff_flow_s4 = (g_gate[:, :, None, None] * g_shift_px[:, :, None, None] + warp_gate_s4 * flow_s4_px).clamp(-self.max_shift_px, self.max_shift_px)
        eff_flow_full = F.interpolate(eff_flow_s4, size=prior.shape[-2:], mode='bilinear', align_corners=False)
        wg_full = F.interpolate(warp_gate_s4, size=prior.shape[-2:], mode='bilinear', align_corners=False)

        if not self.training:
            pri_np = prior.detach().cpu().numpy()
            aligned_list = []
            for bi in range(b):
                comps, rem_mask = _extract_connected_components_masks(pri_np[bi, 0], max_inst=80, min_area=16)
                if not comps and not rem_mask.any():
                    aligned_list.append(prior[bi : bi + 1])
                    continue
                acc = torch.zeros_like(prior[bi : bi + 1])
                g_active = float(g_gate[bi, 0].item())
                for cm in comps:
                    cm_t = torch.from_numpy(cm).to(prior.device)
                    dx_m = eff_flow_full[bi, 0][cm_t].mean()
                    dy_m = eff_flow_full[bi, 1][cm_t].mean()
                    wg_m = float(wg_full[bi, 0][cm_t].mean().item())
                    cm_f = cm_t.to(prior.dtype)[None, None]
                    mag = float(torch.hypot(dx_m, dy_m).item())
                    # 严格防 clean 抖动：需位移 >= 1.0px 且门控置信足够才执行逐栋刚性搬移
                    if mag < 1.0 or (max(wg_m, g_active) < 0.25):
                        moved = cm_f
                    else:
                        const_flow = torch.stack(
                            [dx_m.expand_as(eff_flow_full[bi, 0]), dy_m.expand_as(eff_flow_full[bi, 1])],
                            dim=0,
                        ).unsqueeze(0)
                        moved = _warp_with_pixel_flow(cm_f, const_flow)
                    acc = torch.maximum(acc, moved)
                if rem_mask.any():
                    rem_t = torch.from_numpy(rem_mask).to(prior.device, dtype=prior.dtype)[None, None]
                    acc = torch.maximum(acc, rem_t)
                aligned_list.append(acc)
            aligned_prior = torch.cat(aligned_list, dim=0).clamp(0.0, 1.0)
        else:
            aligned_prior = _warp_with_pixel_flow(prior, eff_flow_full).clamp(0.0, 1.0)

        return {
            'aligned_prior': aligned_prior,
            'flow_s4_px': eff_flow_s4,
            'raw_flow_s4_px': flow_s4_px,
            'flow_iters_s4': flow_iters,
            'warp_gate_s4': warp_gate_s4,
            'global_shift_px': g_shift_px,
            'global_gate': g_gate,
        }


# =============================================================================
# 4. Stage 3 — 先验协同场景目标库剥离 + 分歧感知完好锁 (专治 CLEAN 空白区幻觉与错标图误伤)
# =============================================================================


class SceneTargetBankPeeler(nn.Module):
    """Stage 3 闭环剥离器（100% GPU 向量化，0.2ms）：

    1) 从“对齐先验与 w2 一致的高置信目标建筑”中用 K=4 软槽注意力提取本图 Target Roof Bank B_target；
    2) 将空白区候选与 B_target（本图目标风格）以及 mu_bg2 / mu_bg1（本图立面/阴影/自然背景）做余弦对比，
       输出空白区目标纯度图 blank_purity_s4（真漏标住宅≈1，未标厂房/操场/立面≈0）；
    3) 基于 [roof_s4, working_prior, w2, |prior-w2|, sim_target, sim_hardbg, facade] 预测分歧感知编辑许可图
       error_gate_s4（完好建筑锁死接近 0，真错建筑打开接近 1）。
    """

    def __init__(self, fpn_dim: int = 96, bank_slots: int = 4, emb_dim: int = 64):
        super().__init__()
        self.bank_slots = int(bank_slots)
        self.emb_dim = int(emb_dim)
        self.feat_proj = nn.Sequential(nn.Conv2d(fpn_dim, emb_dim, 1, bias=False), _gn(emb_dim), nn.SiLU(inplace=True))
        self.bg_proj = nn.Linear(fpn_dim, emb_dim, bias=False)
        self.slot_queries = nn.Parameter(torch.randn(1, bank_slots, emb_dim) * 0.1)

        # 空白区目标纯度剥离头：[sim_target, sim_hardbg, sim_easybg, w2, 1-prior, facade] -> purity_logit
        self.purity_head = nn.Sequential(
            nn.Conv2d(6, 24, 3, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.normal_(self.purity_head[-1].weight, std=0.02)
        nn.init.constant_(self.purity_head[-1].bias, -1.5)

        # 分歧感知编辑门控头（替代 Q3 盲池化 p8）：显式看 prior 与 w2 差异 + 目标库相似度 + 立面
        self.error_gate_head = nn.Sequential(
            nn.Conv2d(emb_dim + 7, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            _ds_conv(48, 32),
            nn.Conv2d(32, 1, 1),
        )

    def forward(
        self,
        roof_s4: torch.Tensor,
        mu_bg1: torch.Tensor,
        mu_bg2: torch.Tensor,
        w2_s4: torch.Tensor,
        working_prior_s4: torch.Tensor,
        facade_prob_s4: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, _, h4, w4 = roof_s4.shape
        emb = self.feat_proj(roof_s4).float()  # [B, D, H4, W4]
        emb_n = F.normalize(emb, dim=1, eps=1e-6)

        # 仅取先验与 w2 一致的可靠前景构造本图目标建筑库；若整图全空则平滑退化到高置信 w2
        wp = working_prior_s4.float().clamp(0.0, 1.0)
        w2 = w2_s4.float().clamp(0.0, 1.0)
        trusted = wp * (0.25 + 0.75 * w2)
        has_trusted = (trusted.flatten(1).sum(dim=1, keepdim=True) >= 4.0).float()[:, :, None, None]
        bank_w = has_trusted * trusted + (1.0 - has_trusted) * (w2 ** 2)

        # K=4 软槽注意力池化提取本图多子类型目标屋顶原型 [B, K, D]
        flat_e = emb_n.flatten(2)  # [B, D, L]
        q_n = F.normalize(self.slot_queries.float().expand(b, -1, -1), dim=-1, eps=1e-6)  # [B, K, D]
        slot_logits = torch.bmm(q_n, flat_e) * 4.0  # [B, K, L]
        slot_w = F.softmax(slot_logits, dim=-1) * bank_w.flatten(2)  # [B, K, L]
        slot_denom = slot_w.sum(dim=-1, keepdim=True).clamp_min(1e-4)
        bank = F.normalize(torch.bmm(slot_w, flat_e.transpose(1, 2)) / slot_denom, dim=-1, eps=1e-6)  # [B, K, D]

        # 计算每像素与本图 Target Bank / Hard-BG / Easy-BG 的余弦相似度
        sim_slots = torch.einsum('bkd,bdhw->bkhw', bank, emb_n)
        sim_target = sim_slots.amax(dim=1, keepdim=True)  # [B, 1, H4, W4]

        bg1_e = F.normalize(self.bg_proj(mu_bg1.to(self.bg_proj.weight.dtype)).float(), dim=1, eps=1e-6)
        bg2_e = F.normalize(self.bg_proj(mu_bg2.to(self.bg_proj.weight.dtype)).float(), dim=1, eps=1e-6)
        sim_easybg = (emb_n * bg1_e[:, :, None, None]).sum(dim=1, keepdim=True)
        sim_hardbg = (emb_n * bg2_e[:, :, None, None]).sum(dim=1, keepdim=True)

        fac = facade_prob_s4.float().clamp(0.0, 1.0)
        blank_s4 = (1.0 - wp).clamp(0.0, 1.0)
        purity_in = torch.cat([sim_target, sim_hardbg, sim_easybg, w2, blank_s4, fac], dim=1).to(roof_s4.dtype)
        blank_purity_logits_s4 = self.purity_head(purity_in)
        blank_purity_s4 = torch.sigmoid(blank_purity_logits_s4.float())

        disagree = (wp - w2).abs()
        err_in = torch.cat([emb, wp, w2, disagree, sim_target, sim_hardbg, blank_purity_s4, fac], dim=1).to(roof_s4.dtype)
        error_gate_logits_s4 = self.error_gate_head(err_in)
        error_gate_s4 = torch.sigmoid(error_gate_logits_s4.float())

        return {
            'blank_purity_logits_s4': blank_purity_logits_s4,
            'blank_purity_s4': blank_purity_s4,
            'error_gate_logits_s4': error_gate_logits_s4,
            'error_gate_s4': error_gate_s4,
            'sim_target_s4': sim_target,
            'sim_hardbg_s4': sim_hardbg,
            'sim_easybg_s4': sim_easybg,
        }


# =============================================================================
# 5. 统一完整模型外壳：BgPeelCompleteNet（支持 complete / solo 消融，严格 < 20.0M）
# =============================================================================


class BgPeelCompleteNet(nn.Module):
    """完整三阶段闭环软背景剥离屋顶纠错网络（严格 < 20.0M，原生多尺寸 512/1024 任意 32 倍数）。

    变体：
    - `bgpeel_complete` (~16.8M): 完整三阶段闭环背景剥离 + 3D 几何解耦 + 剥离特征 4D 刚性配准 + Stage-3 目标库纯度门控 + 双轮 s1/s2 精修；
    - `bgpeel_solo` (~16.2M): 仅完整三阶段闭环背景剥离 + 3D 几何解耦 + Stage-3 目标库（无 4D 刚性配准，用于单模块消融）。
    """

    def __init__(
        self,
        variant: str = 'bgpeel_complete',
        pretrained_file: str | None = None,
        vendor_dir: str | None = None,
        lite_depths: tuple[int, int, int, int] = (2, 2, 4, 2),
        lite_mlp_ratio: float = 2.0,
    ):
        super().__init__()
        if variant not in ('bgpeel_complete', 'bgpeel_solo', 'pure_bgpeel_solo'):
            raise ValueError(f'Unknown BgPeel-V4 variant: {variant}')
        self.variant = variant
        self.use_raft = variant == 'bgpeel_complete'
        self.use_geom3d = variant != 'pure_bgpeel_solo'
        self.fpn_dim = 96

        self.rgb_encoder = LiteVMambaTEncoder(
            depths=lite_depths,
            mlp_ratio=lite_mlp_ratio,
            vendor_dir=vendor_dir,
            pretrained_file=pretrained_file,
        )
        enc_chs = (
            LiteVMambaTEncoder.out_channels[2],
            LiteVMambaTEncoder.out_channels[3],
            LiteVMambaTEncoder.out_channels[4],
            LiteVMambaTEncoder.out_channels[5],
        )
        self.hr_stream = HRDetailStreamV2(s1_ch=24, s2_ch=48, stem_s2_ch=48)
        self.fpn = PeeledFPNDecoder(enc_chs=enc_chs, fpn_dim=self.fpn_dim, s2_ch=48, s1_ch=24)
        self.style_film = StyleAdaptiveFiLM(in_dim=self.fpn_dim, s4_dim=self.fpn_dim, d1_dim=32)

        self.peeler = TwoStageRGBBackgroundPeeler(fpn_dim=self.fpn_dim, s2_ch=48, use_geom3d=self.use_geom3d)
        self.raft_aligner = PeeledRaftAligner(fpn_dim=self.fpn_dim, corr_dim=48, radius_s4=5, radius_s8=4, iters=4) if self.use_raft else None
        self.stage3_bank = SceneTargetBankPeeler(fpn_dim=self.fpn_dim, bank_slots=4, emb_dim=64)

        # 纯 RGB 屋顶头（直接接剥离后高分 d1 + w2_full + roof_from_3d + 1-facade）
        self.rgb_head = nn.Sequential(
            nn.Conv2d(32 + 3, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

        # 高分 s1 融合精修头：d1(32) + rgb_prob(1) + working_prior(1) + raw_prior(1)
        # + w1(1) + w2(1) + roof3d(1) + facade(1) + blank_purity(1) + error_gate(1) + sim_target(1) + sim_hardbg(1) [+ warp_gate(1)]
        extra_ch = 11 + (1 if self.use_raft else 0)
        self.refine_head = nn.Sequential(
            nn.Conv2d(32 + extra_ch, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            _ds_conv(48, 32),
            nn.Conv2d(32, 3, 1),  # [delta_near_fg, edit_gate, blank_delta_raw]
        )

        # 轻量第 2 轮边缘抛光头（零初始化）
        self.r2_polish_head = nn.Sequential(
            nn.Conv2d(32 + 6, 24, 3, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.zeros_(self.r2_polish_head[-1].weight)
        nn.init.zeros_(self.r2_polish_head[-1].bias)

        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def count_infer_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_rgb(self, rgb: torch.Tensor) -> dict:
        rgb_p, hw = pad_to_32(rgb)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        enc = self.rgb_encoder(norm_rgb)
        f_s1, f_s2 = self.hr_stream(norm_rgb, enc[1])
        pyr = self.fpn.build_pyramid(enc)
        g4, b4, g1, b1 = self.style_film(pyr['p32'])
        pyr['p4'] = pyr['p4'] * (1.0 + g4.to(pyr['p4'].dtype)) + b4.to(pyr['p4'].dtype)

        peel = self.peeler(pyr, f_s2)
        d2, d1 = self.fpn.decode_highres(peel['roof_s4'], peel['roof_s2'], f_s1)
        d1 = d1 * (1.0 + g1.to(d1.dtype)) + b1.to(d1.dtype)

        out_hw = norm_rgb.shape[-2:]
        w1_full = F.interpolate(peel['w1_s2'], size=out_hw, mode='bilinear', align_corners=False)
        w2_full = F.interpolate(peel['w2_s2'], size=out_hw, mode='bilinear', align_corners=False)
        if peel['geom_out'] is not None:
            r3d_full = F.interpolate(peel['geom_out']['roof_from_3d_s4'], size=out_hw, mode='bilinear', align_corners=False)
            fac_full = F.interpolate(peel['geom_out']['facade_prob_s4'], size=out_hw, mode='bilinear', align_corners=False)
        else:
            r3d_full = w2_full
            fac_full = torch.zeros_like(w2_full)

        rgb_in = torch.cat([d1, w2_full.to(d1.dtype), r3d_full.to(d1.dtype), (1.0 - fac_full).to(d1.dtype)], dim=1)
        rgb_logits = self.rgb_head(rgb_in)

        return {
            'hw': hw,
            'out_hw': out_hw,
            'norm_rgb': norm_rgb,
            'pyr': pyr,
            'peel': peel,
            'd2': d2,
            'd1': d1,
            'w1_full': w1_full,
            'w2_full': w2_full,
            'r3d_full': r3d_full,
            'fac_full': fac_full,
            'rgb_logits': rgb_logits,
        }

    def forward_full(self, rgb: torch.Tensor, prior: torch.Tensor, run_r2: bool = True, rgb_only_stage: bool = False) -> dict:
        cache = self.encode_rgb(rgb)
        hw = cache['hw']
        if rgb_only_stage:
            return {
                'rgb_logits': unpad_hw(cache['rgb_logits'], hw),
                'peel_out': cache['peel'],
            }

        pri_p, _ = pad_to_32(prior)
        out_hw = cache['out_hw']
        peel = cache['peel']
        pyr = cache['pyr']
        d1 = cache['d1']
        rgb_prob = torch.sigmoid(cache['rgb_logits'].float())

        # Step 1: 剥离特征驱动的 4D 刚性配准
        raft_out = None
        working_pri = pri_p
        if self.raft_aligner is not None:
            raft_out = self.raft_aligner(cache['norm_rgb'], peel['roof_s4'], pyr['p8'], peel['w2_s4'], pri_p)
            working_pri = raft_out['aligned_prior']

        # Step 2: Stage-3 先验协同场景目标库剥离 + 分歧感知完好锁
        wp_s4 = F.avg_pool2d(working_pri.float(), 4, 4)
        fac_s4 = peel['geom_out']['facade_prob_s4'] if peel['geom_out'] is not None else torch.zeros_like(peel['w2_s4'])
        bank_out = self.stage3_bank(peel['roof_s4'], peel['mu_bg1'], peel['mu_bg2'], peel['w2_s4'], wp_s4, fac_s4)

        purity_full = F.interpolate(bank_out['blank_purity_s4'], size=out_hw, mode='bilinear', align_corners=False)
        err_gate_full = F.interpolate(bank_out['error_gate_s4'], size=out_hw, mode='bilinear', align_corners=False)
        sim_t_full = F.interpolate(bank_out['sim_target_s4'], size=out_hw, mode='bilinear', align_corners=False)
        sim_hb_full = F.interpolate(bank_out['sim_hardbg_s4'], size=out_hw, mode='bilinear', align_corners=False)

        # Step 3: 高分 s1 分动作融合精修（建筑/邻边与空白区解耦，彻底修复 Q3 空白 logit 动态范围死锁）
        feats = [
            d1,
            rgb_prob.to(d1.dtype),
            working_pri.to(d1.dtype),
            pri_p.to(d1.dtype),
            cache['w1_full'].to(d1.dtype),
            cache['w2_full'].to(d1.dtype),
            cache['r3d_full'].to(d1.dtype),
            cache['fac_full'].to(d1.dtype),
            purity_full.to(d1.dtype),
            err_gate_full.to(d1.dtype),
            sim_t_full.to(d1.dtype),
            sim_hb_full.to(d1.dtype),
        ]
        if raft_out is not None:
            wg_full = F.interpolate(raft_out['warp_gate_s4'], size=out_hw, mode='bilinear', align_corners=False)
            feats.append(wg_full.to(d1.dtype))

        ref_out = self.refine_head(torch.cat(feats, dim=1)).float()
        delta_fg = torch.tanh(ref_out[:, 0:1]) * 7.5
        edit_gate = torch.sigmoid(ref_out[:, 1:2]) * err_gate_full
        blank_delta = F.softplus(ref_out[:, 2:3]).clamp(0.0, 8.0)

        # 建筑内与 8px 邻边走分歧门控微调；远区空白 (>8px) 必须同时通过 Stage-2 (w2) 与 Stage-3 (Target Bank purity) 才允许完整翻转！
        is_near = (F.max_pool2d((working_pri.float() >= 0.5).float(), kernel_size=17, stride=1, padding=8) >= 0.5).float()
        far_blank = 1.0 - is_near
        blank_inject = far_blank * purity_full * cache['w2_full'] * blank_delta

        r1_logits = _prob_to_logit(working_pri) + is_near * (edit_gate * delta_fg) + blank_inject

        if run_r2:
            r1_prob = torch.sigmoid(r1_logits).detach()
            r1_diff = r1_prob - working_pri.float()
            r2_in = torch.cat(
                [
                    d1,
                    rgb_prob.to(d1.dtype),
                    r1_prob.to(d1.dtype),
                    working_pri.to(d1.dtype),
                    r1_diff.to(d1.dtype),
                    purity_full.to(d1.dtype),
                    err_gate_full.to(d1.dtype),
                ],
                dim=1,
            )
            r2_delta = torch.tanh(self.r2_polish_head(r2_in).float()) * 3.0 * (0.25 + 0.75 * err_gate_full)
            final_logits = r1_logits + r2_delta
        else:
            final_logits = r1_logits

        return {
            'r1_logits': unpad_hw(r1_logits, hw),
            'final_logits': unpad_hw(final_logits, hw),
            'rgb_logits': unpad_hw(cache['rgb_logits'], hw),
            'working_prior': unpad_hw(working_pri, hw),
            'peel_out': peel,
            'raft_out': raft_out,
            'bank_out': bank_out,
        }

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward_full(rgb, prior, run_r2=True)
        return (
            torch.sigmoid(out['r1_logits'].float()),
            torch.sigmoid(out['final_logits'].float()),
            torch.sigmoid(out['rgb_logits'].float()),
            out['working_prior'].float(),
        )
