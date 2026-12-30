"""PhysAero-MorphNet: 跨领域新一代轻量化屋顶纠错架构（严格 < 20.0M、零蒸馏、零教师、严格原生 1024 与 512）。

跳出传统“编码器-解码器像素分类头”定式，融合四大跨领域物理与信号处理范式：
1. 【语音鸡尾酒会盲源分离 (Conv-TasNet / BSS)】-> Complete4SourceBSS:
   将混合视觉特征完备正交分解为 4 个互斥物理源之和 F ≈ F_roof + F_facade + F_hard_bg + F_easy_bg，
   配能量守恒混合重构损失 + 4x4 Gram 矩阵正交分离损失（零额外人工标注）。
2. 【雷达可转向匹配滤波 & 医学血管方向场】-> ManhattanOrientedStripBlock:
   预测无周期跳变的建筑主轴双倍角方向场 (cos 2θ, sin 2θ)（用目标轮廓梯度自监督），
   沿每像素自身主轴 θ 与正交墙边 θ+90° 执行可微双轴 1D 方向条带扫描，无论屋顶旋转多少度均贴直边聚合。
3. 【计算流体力学 & 水平集各向异性扩散 (LDDMM + Perona-Malik ARD-PDE)】-> NeuralARDPDEEvolver:
   - Advection（质量守恒平流）：由纯净 BSS 屋顶源驱动低显存 4D 相关体 + 4 步 ConvGRU 刚性搬移（真逐实例 shift 监督）；
   - Anisotropic Edge-Stopping Diffusion（边缘刹停扩散）：4 邻域离散散度 div(g(∇F_roof) ∇u) 在屋顶内部自动填平缺角，
     碰到真实轮廓强边 (g→0) 瞬间物理刹停；
   - Reaction（本图目标库反应源汇）：K=4 场景目标库 vs 3 类 BSS 背景源原型对比，精准补真漏标、拒未标厂房。
4. 【物理能量势阱最小化 (Energy-Based Proximal Unrolling)】-> 自停信任弹簧 λ_trust:
   在 4 步可微 PDE 演化中引入先验信任势阱弹簧，CLEAN 建筑天然位于能量极小值谷底自动静止零误伤。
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


def _ds_conv(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
        nn.Conv2d(in_ch, out_ch, 1, bias=False),
        _gn(out_ch),
        nn.SiLU(inplace=True),
    )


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
    gray = x.mean(dim=1, keepdim=True) if x.shape[1] > 1 else x
    gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
    return torch.cat([gx, gy], dim=1)


def _extract_connected_components_masks(mask_2d: np.ndarray, max_inst: int = 80, min_area: int = 16) -> tuple[list[np.ndarray], np.ndarray]:
    from scipy.ndimage import label as cc_label

    lbl, n = cc_label(mask_2d > 0.5)
    if n <= 0:
        return [], np.zeros_like(mask_2d, dtype=bool)
    areas = np.bincount(lbl.ravel())
    areas[0] = 0
    ordered = [int(i) for i in np.argsort(-areas) if areas[i] >= min_area]
    picked = ordered[:max_inst]
    comps = [(lbl == i) for i in picked]
    rem = (lbl > 0) & (~np.isin(lbl, picked)) if picked else (lbl > 0)
    return comps, rem


# =============================================================================
# 1. 高分双流底座 + 风格调制
# =============================================================================


class HRStemFusion(nn.Module):
    def __init__(self, s1_ch: int = 24, s2_ch: int = 48, stem_s2_ch: int = 48):
        super().__init__()
        self.s1_block = nn.Sequential(nn.Conv2d(5, s1_ch, 3, padding=1, bias=False), _gn(s1_ch), nn.SiLU(inplace=True), _ds_conv(s1_ch, s1_ch))
        self.s1_down = nn.Sequential(nn.Conv2d(s1_ch, s2_ch // 2, 3, stride=2, padding=1, bias=False), _gn(s2_ch // 2), nn.SiLU(inplace=True))
        self.s2_fuse = nn.Sequential(nn.Conv2d(s2_ch // 2 + stem_s2_ch, s2_ch, 3, padding=1, bias=False), _gn(s2_ch), nn.SiLU(inplace=True), _ds_conv(s2_ch, s2_ch))

    def forward(self, norm_rgb: torch.Tensor, stem_s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f1 = self.s1_block(torch.cat([norm_rgb, _compute_sobel_edges(norm_rgb)], dim=1))
        d2 = self.s1_down(f1)
        if stem_s2.shape[-2:] != d2.shape[-2:]:
            stem_s2 = F.interpolate(stem_s2, size=d2.shape[-2:], mode='bilinear', align_corners=False)
        f2 = self.s2_fuse(torch.cat([d2, stem_s2.to(d2.dtype)], dim=1))
        return f1, f2


class StyleFiLM(nn.Module):
    def __init__(self, c32: int = 96, c4: int = 96, c1: int = 32):
        super().__init__()
        self.c4, self.c1 = int(c4), int(c1)
        self.mlp = nn.Sequential(nn.Linear(c32 * 2, 64), nn.SiLU(inplace=True), nn.Linear(64, (c4 + c1) * 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, p32: torch.Tensor):
        mf = p32.float().mean(dim=(2, 3))
        sf = p32.float().var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
        g4, b4, g1, b1 = torch.split(self.mlp(torch.cat([mf, sf], dim=1)), [self.c4, self.c4, self.c1, self.c1], dim=1)
        return (
            (0.4 * torch.tanh(g4))[:, :, None, None],
            (0.4 * torch.tanh(b4))[:, :, None, None],
            (0.4 * torch.tanh(g1))[:, :, None, None],
            (0.4 * torch.tanh(b1))[:, :, None, None],
        )


# =============================================================================
# 2. 跨语音分离领域：Complete4SourceBSS（4 源完备正交盲源分离器 + 3D 视差耦合）
# =============================================================================


class Complete4SourceBSS(nn.Module):
    """借语音鸡尾酒会盲源分离思想，将混合特征 F_mix 完备正交分解为 4 个物理互斥源：
    - source 0: roof (屋顶源)
    - source 1: facade (侧立面源)
    - source 2: hard_bg (阴影/操场/硬地难负例源)
    - source 3: easy_bg (自然植被/水体/空地易背景源)
    满足：F_mix ≈ Recon(S_0 + S_1 + S_2 + S_3)，且 4 源全局原型 Gram 矩阵逼近 I_4！
    """

    def __init__(self, fpn_dim: int = 96, s2_ch: int = 48, src_dim: int = 48):
        super().__init__()
        self.fpn_dim = int(fpn_dim)
        self.src_dim = int(src_dim)

        self.mix_fuse_s4 = nn.Sequential(
            nn.Conv2d(fpn_dim * 4, fpn_dim, 1, bias=False),
            _gn(fpn_dim),
            nn.SiLU(inplace=True),
            _ds_conv(fpn_dim, fpn_dim),
        )
        # 3D 几何视差显式辅助（仅用 BONAI 公开多边形，零教师）
        self.tilt_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(fpn_dim, 64), nn.SiLU(inplace=True), nn.Linear(64, 2))
        self.height_head = nn.Sequential(_ds_conv(fpn_dim, 48), nn.Conv2d(48, 3, 1))
        self.footprint_head = nn.Sequential(_ds_conv(fpn_dim, 48), nn.Conv2d(48, 1, 1))

        # 4 源独立编码投影（类似 Conv-TasNet 多路分离掩膜）
        self.s4_to_s2 = nn.Conv2d(fpn_dim, 48, 1, bias=False)
        self.mix_s2_enc = nn.Sequential(
            nn.Conv2d(s2_ch + 48 + 1, src_dim, 3, padding=1, bias=False),
            _gn(src_dim),
            nn.SiLU(inplace=True),
            _ds_conv(src_dim, src_dim),
        )
        # 4 源空间竞争 logits（[roof, facade, hard_bg, easy_bg]）与 4 路子空间特征门控
        self.source_logits_head = nn.Sequential(_ds_conv(src_dim, 32), nn.Conv2d(32, 4, 1))
        self.source_masks_head = nn.Conv2d(src_dim, 4 * src_dim, 1, groups=4)
        self.mix_recon_head = nn.Conv2d(src_dim, src_dim, 1, bias=False)

        # 将高纯度屋顶源投影回 s4（供 4D 平流与目标库使用）
        self.roof_s2_to_s4 = nn.Sequential(
            nn.Conv2d(src_dim + fpn_dim, fpn_dim, 3, stride=2, padding=1, bias=False),
            _gn(fpn_dim),
            nn.SiLU(inplace=True),
            _ds_conv(fpn_dim, fpn_dim),
        )

    def forward(self, pyr: dict[str, torch.Tensor], f_s2: torch.Tensor) -> dict[str, torch.Tensor]:
        p4, p8, p16, p32 = pyr['p4'], pyr['p8'], pyr['p16'], pyr['p32']
        s4_hw = p4.shape[-2:]
        s2_hw = f_s2.shape[-2:]

        mix_s4 = self.mix_fuse_s4(
            torch.cat(
                [
                    p4,
                    F.interpolate(p8, size=s4_hw, mode='bilinear', align_corners=False),
                    F.interpolate(p16, size=s4_hw, mode='bilinear', align_corners=False),
                    F.interpolate(p32, size=s4_hw, mode='bilinear', align_corners=False),
                ],
                dim=1,
            )
        )

        # 3D 视差几何推演 roof_from_3d
        tilt_dir = F.normalize(self.tilt_head(p32).float(), dim=1, eps=1e-6)
        hr = self.height_head(mix_s4).float()
        offset_s4 = F.softplus(hr[:, :1]) * 10.0 * tilt_dir[:, :, None, None] + torch.tanh(hr[:, 1:3]) * 8.0
        fp_logits_s4 = self.footprint_head(mix_s4)
        roof_from_3d_s4 = _warp_with_pixel_flow(torch.sigmoid(fp_logits_s4.float()), offset_s4 / 4.0)
        r3d_s2 = F.interpolate(roof_from_3d_s4, size=s2_hw, mode='bilinear', align_corners=False)

        # 在 s2 (2px) 构造混合观测 F_mix_s2 并完备分离为 4 源
        mix_s2 = self.mix_s2_enc(torch.cat([f_s2, F.interpolate(self.s4_to_s2(mix_s4), size=s2_hw, mode='bilinear', align_corners=False), r3d_s2.to(f_s2.dtype)], dim=1))
        src_logits_s2 = self.source_logits_head(mix_s2)  # [B, 4, H2, W2]
        src_probs_s2 = F.softmax(src_logits_s2.float(), dim=1)  # 4 源互斥概率和=1

        b, d, h2, w2 = mix_s2.shape
        # 4 路子空间滤波掩膜 [B, 4, D, H2, W2]
        sub_gates = torch.sigmoid(self.source_masks_head(mix_s2).view(b, 4, d, h2, w2).float())
        sources_s2 = mix_s2.float().unsqueeze(1) * sub_gates * (0.15 + 0.85 * src_probs_s2.unsqueeze(2))  # [B, 4, D, H2, W2]

        # 能量守恒混合重构：4 源相加重构 mix_s2
        recon_s2 = self.mix_recon_head(sources_s2.sum(dim=1).to(mix_s2.dtype))

        # 提取 4 个源的全局原型 [B, 4, D]（供 Gram 矩阵正交分离与 Stage-3 对比！）
        w_src = src_probs_s2.unsqueeze(2)  # [B, 4, 1, H2, W2]
        protos = (sources_s2 * w_src).sum(dim=(3, 4)) / w_src.sum(dim=(3, 4)).clamp_min(1e-3)  # [B, 4, D]

        roof_src_s2 = sources_s2[:, 0].to(mix_s2.dtype)
        mix_s4_u2 = F.interpolate(mix_s4, size=s2_hw, mode='bilinear', align_corners=False)
        roof_src_s4 = self.roof_s2_to_s4(torch.cat([roof_src_s2, mix_s4_u2], dim=1))
        if roof_src_s4.shape[-2:] != s4_hw:
            roof_src_s4 = F.interpolate(roof_src_s4, size=s4_hw, mode='bilinear', align_corners=False)

        return {
            'mix_s2': mix_s2,
            'recon_s2': recon_s2,
            'source_logits_s2': src_logits_s2,
            'source_probs_s2': src_probs_s2,  # [0:roof, 1:facade, 2:hard_bg, 3:easy_bg]
            'source_protos': protos,          # [B, 4, D]
            'roof_src_s2': roof_src_s2,
            'roof_src_s4': roof_src_s4,
            'geom_out': {
                'scene_tilt': tilt_dir,
                'offset_s4': offset_s4,
                'footprint_logits_s4': fp_logits_s4,
                'roof_from_3d_s4': roof_from_3d_s4,
            },
        }


# =============================================================================
# 3. 跨雷达/医学可转向滤波领域：ManhattanOrientedStripBlock（双倍角方向场 + 双轴方向条带扫描）
# =============================================================================


class ManhattanOrientedStripBlock(nn.Module):
    """预测无周期跳变的建筑主轴双倍角方向场 (cos 2θ, sin 2θ)，沿每像素自身主轴 θ 与正交墙边 θ+90°
    执行可微 1D 长距离条带采样卷积（在 s2 上采样 {-6, -3, 0, +3, +6} ≈ 原图 ±12px 笔直墙边）。
    """

    def __init__(self, ch: int = 48, offsets: tuple[float, ...] = (-6.0, -3.0, 0.0, 3.0, 6.0)):
        super().__init__()
        self.offsets = tuple(float(o) for o in offsets)
        k = len(self.offsets)
        self.orient_head = nn.Sequential(_ds_conv(ch + 2, 32), nn.Conv2d(32, 2, 1))  # (cos2t, sin2t)
        self.w_along = nn.Parameter(torch.zeros(1, ch, k, 1, 1))
        self.w_ortho = nn.Parameter(torch.zeros(1, ch, k, 1, 1))
        with torch.no_grad():
            self.w_along[:, :, k // 2] = 0.5
            self.w_ortho[:, :, k // 2] = 0.5
        self.fuse = nn.Sequential(nn.Conv2d(ch * 3, ch, 1, bias=False), _gn(ch), nn.SiLU(inplace=True))

    def _sample_along_dir(self, feat: torch.Tensor, dx_dir: torch.Tensor, dy_dir: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        yy = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=torch.float32)
        xx = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        sx = 2.0 / max(w - 1, 1)
        sy = 2.0 / max(h - 1, 1)
        acc = torch.zeros((b, c, h, w), device=feat.device, dtype=torch.float32)
        feat_f = feat.float()
        for idx, step in enumerate(self.offsets):
            if step == 0.0:
                sampled = feat_f
            else:
                nx = gx.unsqueeze(0) + (step * dx_dir) * sx
                ny = gy.unsqueeze(0) + (step * dy_dir) * sy
                grid = torch.stack([nx, ny], dim=-1)
                sampled = F.grid_sample(feat_f, grid, mode='bilinear', padding_mode='border', align_corners=True)
            acc = acc + sampled * weights[:, :, idx]
        return acc.to(feat.dtype)

    def forward(self, roof_s2: torch.Tensor, rgb_edges_s2: torch.Tensor) -> dict[str, torch.Tensor]:
        raw_d = self.orient_head(torch.cat([roof_s2, rgb_edges_s2.to(roof_s2.dtype)], dim=1)).float()
        # 单位双倍角向量 (c2, s2) = (cos 2θ, sin 2θ)
        d2 = F.normalize(raw_d, dim=1, eps=1e-6)
        c2 = d2[:, 0]  # [B, H2, W2]
        s2 = d2[:, 1]
        # 无奇异点半角公式恢复主轴单位向量 e1=(cos θ, sin θ) 与正交轴 e2=(-sin θ, cos θ)
        cos_t = torch.sqrt(((1.0 + c2) * 0.5).clamp_min(1e-6))
        sin_t = torch.sign(s2 + 1e-6) * torch.sqrt(((1.0 - c2) * 0.5).clamp_min(1e-6))

        f_along = self._sample_along_dir(roof_s2, cos_t, sin_t, self.w_along)
        f_ortho = self._sample_along_dir(roof_s2, -sin_t, cos_t, self.w_ortho)
        out_s2 = roof_s2 + self.fuse(torch.cat([roof_s2, f_along, f_ortho], dim=1))
        return {'oriented_roof_s2': out_s2, 'orient_double_s2': d2}


# =============================================================================
# 4. 跨计算流体力学 & 能量势阱最小化领域：4D 剥离平流 + 4 步可微 ARD-PDE 演化器
# =============================================================================


class FastLocal4DCorrVolume(nn.Module):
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
            fp_row = fp_pad[:, :, dy : dy + h, :].unfold(3, w, 1)
            rows.append(torch.einsum('bchw,bchkw->bkhw', fi, fp_row))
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


class BSSAdvectionAligner(nn.Module):
    """由 BSS 纯净屋顶源驱动的质量守恒平流刚性配准器（专杀 SHIFT）。"""

    def __init__(self, fpn_dim: int = 96, corr_dim: int = 48, radius_s4: int = 5, radius_s8: int = 4, iters: int = 4, max_shift_px: float = 24.0):
        super().__init__()
        self.iters = int(iters)
        self.max_shift_px = float(max_shift_px)
        self.img_proj_s4 = nn.Sequential(nn.Conv2d(fpn_dim + 5, corr_dim, 3, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))
        self.img_proj_s8 = nn.Sequential(nn.Conv2d(fpn_dim + 1, corr_dim, 3, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))
        self.pri_enc_s4 = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False), _gn(24), nn.SiLU(inplace=True),
            nn.Conv2d(24, corr_dim, 3, stride=2, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True),
        )
        self.pri_enc_s8 = nn.Sequential(nn.Conv2d(corr_dim, corr_dim, 3, stride=2, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))
        self.corr_s4 = FastLocal4DCorrVolume(radius=radius_s4)
        self.corr_s8 = FastLocal4DCorrVolume(radius=radius_s8)
        c_corr = (2 * radius_s4 + 1) ** 2 + (2 * radius_s8 + 1) ** 2
        self.corr_compress = nn.Sequential(nn.Conv2d(c_corr, 64, 1, bias=False), _gn(64), nn.SiLU(inplace=True), nn.Conv2d(64, 48, 3, padding=1, bias=False), _gn(48), nn.SiLU(inplace=True))
        self.ctx_init = nn.Sequential(nn.Conv2d(fpn_dim + corr_dim + 1, 64, 3, padding=1, bias=False), _gn(64), nn.Tanh())
        self.gru = ConvGRUUpdater(h_dim=64, in_dim=48 + 2 + 1)
        self.delta_flow_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 2, 1))
        self.gate_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 1, 1))
        self.global_shift_head = nn.Sequential(nn.Linear(64 + 2, 48), nn.SiLU(inplace=True), nn.Linear(48, 3))
        nn.init.zeros_(self.delta_flow_head[-1].weight)
        nn.init.zeros_(self.delta_flow_head[-1].bias)
        nn.init.zeros_(self.global_shift_head[-1].weight)
        nn.init.constant_(self.global_shift_head[-1].bias, -2.0)

    def forward(self, norm_rgb: torch.Tensor, roof_s4: torch.Tensor, p8: torch.Tensor, p_roof_s4: torch.Tensor, prior: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb_e4 = F.avg_pool2d(_compute_sobel_edges(norm_rgb), 4, 4)
        pr_e4 = _compute_sobel_edges(p_roof_s4)
        f_img_s4 = self.img_proj_s4(torch.cat([roof_s4, p_roof_s4.to(roof_s4.dtype), pr_e4.to(roof_s4.dtype), rgb_e4.to(roof_s4.dtype)], dim=1))
        pr_s8 = F.avg_pool2d(p_roof_s4, 2, 2)
        if pr_s8.shape[-2:] != p8.shape[-2:]:
            pr_s8 = F.interpolate(pr_s8, size=p8.shape[-2:], mode='bilinear', align_corners=False)
        f_img_s8 = self.img_proj_s8(torch.cat([p8 * (0.25 + 0.75 * pr_s8.to(p8.dtype)), pr_s8.to(p8.dtype)], dim=1))

        f_pri_s4_0 = self.pri_enc_s4(torch.cat([prior, _compute_sobel_edges(prior)], dim=1))
        f_pri_s8_0 = self.pri_enc_s8(f_pri_s4_0)
        pri_s4 = F.avg_pool2d(prior.float(), 4, 4)
        h = self.ctx_init(torch.cat([roof_s4, f_pri_s4_0, (pri_s4 - p_roof_s4).abs().to(roof_s4.dtype)], dim=1))
        b, _, h4, w4 = f_img_s4.shape
        flow_s4_px = torch.zeros((b, 2, h4, w4), device=prior.device, dtype=torch.float32)

        flow_iters = []
        for _ in range(self.iters):
            c4 = self.corr_s4(f_img_s4, _warp_with_pixel_flow(f_pri_s4_0, flow_s4_px / 4.0))
            c8 = F.interpolate(self.corr_s8(f_img_s8, _warp_with_pixel_flow(f_pri_s8_0, F.avg_pool2d(flow_s4_px, 2, 2) / 8.0)), size=(h4, w4), mode='bilinear', align_corners=False)
            corr_f = self.corr_compress(torch.cat([c4, c8], dim=1))
            h = self.gru(h, torch.cat([corr_f, (flow_s4_px / self.max_shift_px).to(h.dtype), pri_s4.to(h.dtype)], dim=1))
            flow_s4_px = (flow_s4_px + torch.tanh(self.delta_flow_head(h).float()) * (self.max_shift_px / float(self.iters))).clamp(-self.max_shift_px, self.max_shift_px)
            flow_iters.append(flow_s4_px)

        warp_gate_s4 = torch.sigmoid(self.gate_head(h).float())
        fg_w = (pri_s4 > 0.1).float()
        fg_d = fg_w.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        g_out = self.global_shift_head(torch.cat([(h.float() * fg_w).sum(dim=(2, 3)) / fg_d.squeeze(-1).squeeze(-1), (flow_s4_px * fg_w).sum(dim=(2, 3)) / (fg_d.squeeze(-1).squeeze(-1) * self.max_shift_px)], dim=1).to(h.dtype)).float()
        g_shift_px = torch.tanh(g_out[:, :2]) * self.max_shift_px
        g_gate = torch.sigmoid(g_out[:, 2:3])

        eff_flow_s4 = (g_gate[:, :, None, None] * g_shift_px[:, :, None, None] + warp_gate_s4 * flow_s4_px).clamp(-self.max_shift_px, self.max_shift_px)
        eff_flow_full = F.interpolate(eff_flow_s4, size=prior.shape[-2:], mode='bilinear', align_corners=False)
        wg_full = F.interpolate(warp_gate_s4, size=prior.shape[-2:], mode='bilinear', align_corners=False)

        if not self.training:
            pri_np = prior.detach().cpu().numpy()
            aligned_list = []
            for bi in range(b):
                comps, rem = _extract_connected_components_masks(pri_np[bi, 0], max_inst=80, min_area=16)
                if not comps and not rem.any():
                    aligned_list.append(prior[bi : bi + 1])
                    continue
                acc = torch.zeros_like(prior[bi : bi + 1])
                g_act = float(g_gate[bi, 0].item())
                for cm in comps:
                    cm_t = torch.from_numpy(cm).to(prior.device)
                    dx_m, dy_m = eff_flow_full[bi, 0][cm_t].mean(), eff_flow_full[bi, 1][cm_t].mean()
                    wg_m = float(wg_full[bi, 0][cm_t].mean().item())
                    cm_f = cm_t.to(prior.dtype)[None, None]
                    if float(torch.hypot(dx_m, dy_m).item()) < 1.0 or max(wg_m, g_act) < 0.25:
                        moved = cm_f
                    else:
                        cfl = torch.stack([dx_m.expand_as(eff_flow_full[bi, 0]), dy_m.expand_as(eff_flow_full[bi, 1])], dim=0).unsqueeze(0)
                        moved = _warp_with_pixel_flow(cm_f, cfl)
                    acc = torch.maximum(acc, moved)
                if rem.any():
                    acc = torch.maximum(acc, torch.from_numpy(rem).to(prior.device, dtype=prior.dtype)[None, None])
                aligned_list.append(acc)
            aligned_prior = torch.cat(aligned_list, dim=0).clamp(0.0, 1.0)
        else:
            aligned_prior = _warp_with_pixel_flow(prior, eff_flow_full).clamp(0.0, 1.0)

        return {'aligned_prior': aligned_prior, 'flow_s4_px': eff_flow_s4, 'flow_iters_s4': flow_iters, 'warp_gate_s4': warp_gate_s4, 'global_shift_px': g_shift_px, 'global_gate': g_gate}


class NeuralARDPDEEvolver(nn.Module):
    """4 步可微平流-反应-边缘刹停各向异性扩散 + 能量势阱最小化演化器（在 s2 原生高分执行）。"""

    def __init__(self, src_dim: int = 48, bank_slots: int = 4, pde_steps: int = 4, dt: float = 0.18):
        super().__init__()
        self.pde_steps = int(pde_steps)
        self.dt = float(dt)
        self.slot_queries = nn.Parameter(torch.randn(1, bank_slots, src_dim) * 0.1)

        # Perona-Malik 物理边缘刹停导率图 g(x,y) ∈ (0,1)：屋顶内部≈1（畅通补缺），强边界/立面交界→0（刹停玻璃墙）
        self.edge_stop_head = nn.Sequential(
            nn.Conv2d(src_dim + 4, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        # 反应源汇 + 能量势阱信任弹簧头：[oriented_roof_s2(48), u_adv(1), src_probs(4), sim_target(1), sim_3bg(3), |u_adv-p_roof|(1)] -> [r_add, r_del, trust_spring, blank_purity_logit]
        self.pde_field_head = nn.Sequential(
            nn.Conv2d(src_dim + 10, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            _ds_conv(48, 32),
            nn.Conv2d(32, 4, 1),
        )
        nn.init.normal_(self.pde_field_head[-1].weight, std=0.02)
        with torch.no_grad():
            self.pde_field_head[-1].bias.copy_(torch.tensor([-1.5, -1.5, 0.8, -1.5]))

    def _anisotropic_div(self, u: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """精确 4 邻域离散各向异性散度 div(g ∇u)，数学上严格满足离散极值原理（dt<=0.2 永不震荡）。"""
        up = F.pad(u, (1, 1, 1, 1), mode='replicate')
        gp = F.pad(g, (1, 1, 1, 1), mode='replicate')
        g_c = gp[:, :, 1:-1, 1:-1]
        u_c = up[:, :, 1:-1, 1:-1]
        flux_n = 0.5 * (g_c + gp[:, :, :-2, 1:-1]) * (up[:, :, :-2, 1:-1] - u_c)
        flux_s = 0.5 * (g_c + gp[:, :, 2:, 1:-1]) * (up[:, :, 2:, 1:-1] - u_c)
        flux_w = 0.5 * (g_c + gp[:, :, 1:-1, :-2]) * (up[:, :, 1:-1, :-2] - u_c)
        flux_e = 0.5 * (g_c + gp[:, :, 1:-1, 2:]) * (up[:, :, 1:-1, 2:] - u_c)
        return flux_n + flux_s + flux_w + flux_e

    def forward(
        self,
        oriented_roof_s2: torch.Tensor,
        source_probs_s2: torch.Tensor,
        source_protos: torch.Tensor,
        u_adv_s2: torch.Tensor,
        orient_double_s2: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, d, h2, w2 = oriented_roof_s2.shape
        p_roof = source_probs_s2[:, 0:1].float()
        p_fac = source_probs_s2[:, 1:2].float()

        # 1. 从平流对齐后高置信前景提取 K=4 本图目标屋顶库 B_target（在 s4 下采样快速计算）
        emb_s4 = F.normalize(F.avg_pool2d(oriented_roof_s2.float(), 2, 2), dim=1, eps=1e-6)
        u_s4 = F.avg_pool2d(u_adv_s2.float(), 2, 2)
        pr_s4 = F.avg_pool2d(p_roof, 2, 2)
        trusted = u_s4 * (0.25 + 0.75 * pr_s4)
        has_tr = (trusted.flatten(1).sum(dim=1, keepdim=True) >= 4.0).float()[:, :, None, None]
        bank_w = has_tr * trusted + (1.0 - has_tr) * (pr_s4 ** 2)

        flat_e = emb_s4.flatten(2)  # [B, D, L]
        qn = F.normalize(self.slot_queries.float().expand(b, -1, -1), dim=-1, eps=1e-6)
        sw = F.softmax(torch.bmm(qn, flat_e) * 4.0, dim=-1) * bank_w.flatten(2)
        bank = F.normalize(torch.bmm(sw, flat_e.transpose(1, 2)) / sw.sum(dim=-1, keepdim=True).clamp_min(1e-4), dim=-1, eps=1e-6)

        emb_s2_n = F.normalize(oriented_roof_s2.float(), dim=1, eps=1e-6)
        sim_target = torch.einsum('bkd,bdhw->bkhw', bank, emb_s2_n).amax(dim=1, keepdim=True)

        # 与 BSS 分离出的 3 类非屋顶源原型（facade / hard_bg / easy_bg）做余弦对比
        bg_protos = F.normalize(source_protos[:, 1:4, :].float(), dim=-1, eps=1e-6)  # [B, 3, D]
        sim_3bg = torch.einsum('bmd,bdhw->bmhw', bg_protos, emb_s2_n)  # [B, 3, H2, W2]

        # 2. 物理边缘刹停导率图 g_s2 ∈ (0, 1)
        grad_pr = _compute_sobel_edges(p_roof)
        edge_in = torch.cat([oriented_roof_s2, grad_pr.to(oriented_roof_s2.dtype), orient_double_s2.to(oriented_roof_s2.dtype)], dim=1)
        edge_stop_s2 = torch.sigmoid(self.edge_stop_head(edge_in).float()) * (1.0 - 0.7 * p_fac)

        # 3. 反应源汇率 R_add, R_del + 能量势阱弹簧刚度 trust + 空白目标纯度
        disagree = (u_adv_s2.float() - p_roof).abs()
        fld_in = torch.cat(
            [oriented_roof_s2, u_adv_s2.to(oriented_roof_s2.dtype), source_probs_s2.to(oriented_roof_s2.dtype), sim_target.to(oriented_roof_s2.dtype), sim_3bg.to(oriented_roof_s2.dtype), disagree.to(oriented_roof_s2.dtype)],
            dim=1,
        )
        fld = self.pde_field_head(fld_in).float()
        blank_purity_logits_s2 = fld[:, 3:4]
        blank_purity_s2 = torch.sigmoid(blank_purity_logits_s2)

        # 远区空白补漏反应项必须经本图目标库纯度门控，防止未标厂房点燃扩散
        is_near = (F.max_pool2d((u_adv_s2.float() >= 0.5).float(), kernel_size=9, stride=1, padding=4) >= 0.5).float()
        r_add = F.softplus(fld[:, 0:1]).clamp(0.0, 4.0) * (is_near + (1.0 - is_near) * blank_purity_s2 * p_roof)
        r_del = F.softplus(fld[:, 1:2]).clamp(0.0, 4.0)
        trust_s2 = torch.sigmoid(fld[:, 2:3])  # 势能谷底信任弹簧强度 ∈ (0, 1)
        spring_k = 1.6 * trust_s2

        # 4. 展开 T=4 步可微 ARD-PDE 物理演化
        u = u_adv_s2.float().clamp(1e-4, 1.0 - 1e-4)
        u_steps = []
        for _ in range(self.pde_steps):
            diff_term = self._anisotropic_div(u, edge_stop_s2)
            react_term = r_add * (1.0 - u) - r_del * u
            spring_term = -spring_k * (u - u_adv_s2.float())
            u = (u + self.dt * (diff_term + react_term + spring_term)).clamp(1e-4, 1.0 - 1e-4)
            u_steps.append(u)

        return {
            'u_pde_s2': u,
            'u_steps_s2': u_steps,
            'edge_stop_s2': edge_stop_s2,
            'trust_s2': trust_s2,
            'blank_purity_logits_s2': blank_purity_logits_s2,
            'blank_purity_s2': blank_purity_s2,
        }


# =============================================================================
# 5. 整网组装：PhysAeroMorphNet（严格 < 20.0M，严格原生 1024 与 512）
# =============================================================================


class PhysAeroMorphNet(nn.Module):
    def __init__(
        self,
        pretrained_file: str | None = None,
        vendor_dir: str | None = None,
        lite_depths: tuple[int, int, int, int] = (2, 2, 4, 2),
        lite_mlp_ratio: float = 2.0,
    ):
        super().__init__()
        fpn_dim = 96
        self.rgb_encoder = LiteVMambaTEncoder(depths=lite_depths, mlp_ratio=lite_mlp_ratio, vendor_dir=vendor_dir, pretrained_file=pretrained_file)
        c4, c8, c16, c32 = LiteVMambaTEncoder.out_channels[2:6]
        self.hr_stem = HRStemFusion(s1_ch=24, s2_ch=48, stem_s2_ch=48)
        self.lat32 = nn.Conv2d(c32, fpn_dim, 1, bias=False)
        self.lat16 = nn.Conv2d(c16, fpn_dim, 1, bias=False)
        self.lat8 = nn.Conv2d(c8, fpn_dim, 1, bias=False)
        self.lat4 = nn.Conv2d(c4, fpn_dim, 1, bias=False)
        self.sm16 = _ds_conv(fpn_dim, fpn_dim)
        self.sm8 = _ds_conv(fpn_dim, fpn_dim)
        self.sm4 = _ds_conv(fpn_dim, fpn_dim)
        self.style_film = StyleFiLM(c32=fpn_dim, c4=fpn_dim, c1=32)

        self.bss = Complete4SourceBSS(fpn_dim=fpn_dim, s2_ch=48, src_dim=48)
        self.manhattan = ManhattanOrientedStripBlock(ch=48, offsets=(-6.0, -3.0, 0.0, 3.0, 6.0))
        self.advection = BSSAdvectionAligner(fpn_dim=fpn_dim, corr_dim=48, radius_s4=5, radius_s8=4, iters=4)
        self.pde_evolver = NeuralARDPDEEvolver(src_dim=48, bank_slots=4, pde_steps=4, dt=0.18)

        # 原生 s1 (1024/512) 细节解码与亚像素抛光
        self.s1_fuse = nn.Sequential(nn.Conv2d(48 + 24, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True))
        self.rgb_head = nn.Sequential(nn.Conv2d(32 + 2, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 1, 1))
        self.s1_polish = nn.Sequential(
            nn.Conv2d(32 + 6, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            _ds_conv(32, 24),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.zeros_(self.s1_polish[-1].weight)
        nn.init.zeros_(self.s1_polish[-1].bias)

        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def count_infer_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_rgb(self, rgb: torch.Tensor) -> dict:
        rgb_p, hw = pad_to_32(rgb)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        enc = self.rgb_encoder(norm_rgb)
        f_s1, f_s2 = self.hr_stem(norm_rgb, enc[1])

        p32 = self.lat32(enc[5])
        p16 = self.sm16(self.lat16(enc[4]) + F.interpolate(p32, size=enc[4].shape[-2:], mode='bilinear', align_corners=False))
        p8 = self.sm8(self.lat8(enc[3]) + F.interpolate(p16, size=enc[3].shape[-2:], mode='bilinear', align_corners=False))
        p4 = self.sm4(self.lat4(enc[2]) + F.interpolate(p8, size=enc[2].shape[-2:], mode='bilinear', align_corners=False))
        g4, b4, g1, b1 = self.style_film(p32)
        p4 = p4 * (1.0 + g4.to(p4.dtype)) + b4.to(p4.dtype)
        pyr = {'p32': p32, 'p16': p16, 'p8': p8, 'p4': p4}

        bss_out = self.bss(pyr, f_s2)
        rgb_e2 = F.avg_pool2d(_compute_sobel_edges(norm_rgb), 2, 2)
        man_out = self.manhattan(bss_out['roof_src_s2'], rgb_e2)

        out_hw = norm_rgb.shape[-2:]
        d1 = self.s1_fuse(torch.cat([F.interpolate(man_out['oriented_roof_s2'], size=out_hw, mode='bilinear', align_corners=False), f_s1], dim=1))
        d1 = d1 * (1.0 + g1.to(d1.dtype)) + b1.to(d1.dtype)

        p_roof_full = F.interpolate(bss_out['source_probs_s2'][:, 0:1], size=out_hw, mode='bilinear', align_corners=False)
        r3d_full = F.interpolate(bss_out['geom_out']['roof_from_3d_s4'], size=out_hw, mode='bilinear', align_corners=False)
        rgb_logits = self.rgb_head(torch.cat([d1, p_roof_full.to(d1.dtype), r3d_full.to(d1.dtype)], dim=1))

        return {
            'hw': hw,
            'out_hw': out_hw,
            'norm_rgb': norm_rgb,
            'pyr': pyr,
            'bss_out': bss_out,
            'man_out': man_out,
            'd1': d1,
            'rgb_logits': rgb_logits,
        }

    def forward_full(self, rgb: torch.Tensor, prior: torch.Tensor, run_r2: bool = True, rgb_only_stage: bool = False) -> dict:
        cache = self.encode_rgb(rgb)
        hw = cache['hw']
        if rgb_only_stage:
            return {
                'rgb_logits': unpad_hw(cache['rgb_logits'], hw),
                'bss_out': cache['bss_out'],
                'man_out': cache['man_out'],
            }

        pri_p, _ = pad_to_32(prior)
        out_hw = cache['out_hw']
        bss_out = cache['bss_out']
        man_out = cache['man_out']
        d1 = cache['d1']
        rgb_prob = torch.sigmoid(cache['rgb_logits'].float())

        # Step 1: BSS 屋顶源驱动质量守恒平流配准
        p_roof_s4 = F.avg_pool2d(bss_out['source_probs_s2'][:, 0:1].float(), 2, 2)
        raft_out = self.advection(cache['norm_rgb'], bss_out['roof_src_s4'], cache['pyr']['p8'], p_roof_s4, pri_p)
        working_pri = raft_out['aligned_prior']

        # Step 2: 4 步可微 ARD-PDE + 能量势阱最小化演化（s2 高分）
        u_adv_s2 = F.avg_pool2d(working_pri.float(), 2, 2)
        pde_out = self.pde_evolver(
            oriented_roof_s2=man_out['oriented_roof_s2'],
            source_probs_s2=bss_out['source_probs_s2'],
            source_protos=bss_out['source_protos'],
            u_adv_s2=u_adv_s2,
            orient_double_s2=man_out['orient_double_s2'],
        )

        # Step 3: 演化终态映射回原生 s1 (1024/512) + 亚像素边缘抛光
        u_pde_full = F.interpolate(pde_out['u_pde_s2'], size=out_hw, mode='bilinear', align_corners=False)
        r1_logits = _prob_to_logit(u_pde_full, eps=0.01)

        if run_r2:
            edge_g_full = F.interpolate(pde_out['edge_stop_s2'], size=out_hw, mode='bilinear', align_corners=False)
            trust_full = F.interpolate(pde_out['trust_s2'], size=out_hw, mode='bilinear', align_corners=False)
            purity_full = F.interpolate(pde_out['blank_purity_s2'], size=out_hw, mode='bilinear', align_corners=False)
            pol_in = torch.cat(
                [d1, rgb_prob.to(d1.dtype), u_pde_full.to(d1.dtype), working_pri.to(d1.dtype), edge_g_full.to(d1.dtype), trust_full.to(d1.dtype), purity_full.to(d1.dtype)],
                dim=1,
            )
            # 抛光幅度同样受能量信任弹簧约束（CLEAN 建筑零抖动）
            pol_delta = torch.tanh(self.s1_polish(pol_in).float()) * 3.5 * (1.0 - 0.75 * trust_full)
            final_logits = r1_logits + pol_delta
        else:
            final_logits = r1_logits

        return {
            'r1_logits': unpad_hw(r1_logits, hw),
            'final_logits': unpad_hw(final_logits, hw),
            'rgb_logits': unpad_hw(cache['rgb_logits'], hw),
            'working_prior': unpad_hw(working_pri, hw),
            'bss_out': bss_out,
            'man_out': man_out,
            'raft_out': raft_out,
            'pde_out': pde_out,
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
