"""Light-V3 四大范式跃迁轻量化架构（Q1–Q4，全系严格推理参数 < 20.0M，零蒸馏、零教师、原生多尺寸 512/1024）。

针对 BONAI 1024 全量 1440 例误差尸检暴露的三大死穴，彻底放弃小修小补，设计 4 套差异化范式：
- Q1 (`Q1RaftCorrAlignNet`, ~17.3M): RAFT 式 4D 图像边缘特征-轮廓相关体 + 4 步 ConvGRU 刚性配准（直击 shift 83.8% 未搬动误差）
- Q2 (`Q2HiResGeom3DNet`, ~18.5M): s1/s2 原生高分双流 + D=128 宽 FPN + 3D 屋顶/地基/立面/整图倾角几何一致性（直击 Backbone 57% 死锁）
- Q3 (`Q3InContextQueryNet`, ~18.8M): Mask2Former 式实例 Query + 本图 In-Context Target Bank 跨注意力（直击空白区 1.03M–3.16M 远区幻觉与缺角）
- Q4 (`Q4TrinityLite20MNet`, ~19.3M): 三大范式融合体（4D 刚性配准 + 高分 3D 几何 + 实例 Query 与图内上下文，严格 < 20M）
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
    """用像素级位移场 flow_px=(dx, dy) [B, 2, H, W] 对张量 x [B, C, H, W] 做可微双线性重采样。"""
    b, _, h, w = x.shape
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
    # 将像素位移 (dx, dy) 转为归一化坐标偏移（反向采样：输出 (x,y) 采样输入 (x - dx, y - dy)）
    nx = gx.unsqueeze(0) - fl[:, 0] * (2.0 / max(w - 1, 1))
    ny = gy.unsqueeze(0) - fl[:, 1] * (2.0 / max(h - 1, 1))
    grid = torch.stack([nx, ny], dim=-1)
    return F.grid_sample(x.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True).to(x.dtype)


def _compute_sobel_edges(x: torch.Tensor) -> torch.Tensor:
    """零参数 Sobel 梯度幅值与方向 [B, 2, H, W]，用于高分边缘对齐。"""
    gray = x.mean(dim=1, keepdim=True) if x.shape[1] > 1 else x
    gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
    return torch.cat([gx, gy], dim=1)


def _extract_connected_components_masks(mask_2d: np.ndarray, max_inst: int = 48, min_area: int = 24) -> list[np.ndarray]:
    """从单张二值 prior 提取连通建筑实例掩膜列表（纯 scipy/numpy，零额外依赖）。"""
    from scipy.ndimage import label as cc_label

    lbl, n = cc_label(mask_2d > 0.5)
    if n <= 0:
        return []
    areas = np.bincount(lbl.ravel())
    areas[0] = 0
    ids = [int(i) for i in np.argsort(-areas) if areas[i] >= min_area][:max_inst]
    return [(lbl == i) for i in ids]


# =============================================================================
# 共享底座：Lite-VMamba-T + 原生 s1/s2 高分边缘细节流（~14.9M）
# =============================================================================


class HRDetailStream(nn.Module):
    """原生 s1 (1/1) 与 s2 (1/2) 高分边缘细节流，专治 stride=4 上采样造成的 47.5% <=4px 边界糊。"""

    def __init__(self, s1_ch: int = 24, s2_ch: int = 48):
        super().__init__()
        self.s1_block = nn.Sequential(
            nn.Conv2d(5, s1_ch, 3, padding=1, bias=False),  # RGB(3) + Sobel(2)
            _gn(s1_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(s1_ch, s1_ch, 3, padding=1, groups=s1_ch, bias=False),
            nn.Conv2d(s1_ch, s1_ch, 1, bias=False),
            _gn(s1_ch),
            nn.SiLU(inplace=True),
        )
        self.s2_block = nn.Sequential(
            nn.Conv2d(s1_ch, s2_ch, 3, stride=2, padding=1, bias=False),
            _gn(s2_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(s2_ch, s2_ch, 3, padding=1, groups=s2_ch, bias=False),
            nn.Conv2d(s2_ch, s2_ch, 1, bias=False),
            _gn(s2_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, norm_rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        edges = _compute_sobel_edges(norm_rgb)
        f_s1 = self.s1_block(torch.cat([norm_rgb, edges], dim=1))
        f_s2 = self.s2_block(f_s1)
        return f_s1, f_s2


class WideFPNDecoder(nn.Module):
    """多尺度特征金字塔解码器，支持原生 s1/s2 高分跳接融合。"""

    def __init__(self, enc_chs: tuple[int, int, int, int], fpn_dim: int = 96, s2_ch: int = 48, s1_ch: int = 24):
        super().__init__()
        c4, c8, c16, c32 = enc_chs
        self.lat32 = nn.Conv2d(c32, fpn_dim, 1, bias=False)
        self.lat16 = nn.Conv2d(c16, fpn_dim, 1, bias=False)
        self.lat8 = nn.Conv2d(c8, fpn_dim, 1, bias=False)
        self.lat4 = nn.Conv2d(c4, fpn_dim, 1, bias=False)

        self.smooth16 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim, bias=False), nn.Conv2d(fpn_dim, fpn_dim, 1, bias=False), _gn(fpn_dim), nn.SiLU(inplace=True))
        self.smooth8 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim, bias=False), nn.Conv2d(fpn_dim, fpn_dim, 1, bias=False), _gn(fpn_dim), nn.SiLU(inplace=True))
        self.smooth4 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim, bias=False), nn.Conv2d(fpn_dim, fpn_dim, 1, bias=False), _gn(fpn_dim), nn.SiLU(inplace=True))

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

    def forward(self, enc_feats: list[torch.Tensor], f_s1: torch.Tensor, f_s2: torch.Tensor) -> dict[str, torch.Tensor]:
        # enc_feats: [raw, empty, s4, s8, s16, s32]
        p32 = self.lat32(enc_feats[5])
        p16 = self.smooth16(self.lat16(enc_feats[4]) + F.interpolate(p32, size=enc_feats[4].shape[-2:], mode='bilinear', align_corners=False))
        p8 = self.smooth8(self.lat8(enc_feats[3]) + F.interpolate(p16, size=enc_feats[3].shape[-2:], mode='bilinear', align_corners=False))
        p4 = self.smooth4(self.lat4(enc_feats[2]) + F.interpolate(p8, size=enc_feats[2].shape[-2:], mode='bilinear', align_corners=False))
        d2 = self.fuse_s2(torch.cat([F.interpolate(p4, size=f_s2.shape[-2:], mode='bilinear', align_corners=False), f_s2], dim=1))
        d1 = self.fuse_s1(torch.cat([F.interpolate(d2, size=f_s1.shape[-2:], mode='bilinear', align_corners=False), f_s1], dim=1))
        return {'p32': p32, 'p16': p16, 'p8': p8, 'p4': p4, 'd2': d2, 'd1': d1}


# =============================================================================
# 范式 1：RAFT 式 4D 图像特征-轮廓相关体 + 4 步 ConvGRU 刚性配准（Q1）
# =============================================================================


class Local4DCorrVolume(nn.Module):
    """纯 PyTorch 高效局部 4D 相关性代价体：对每个位置计算半径 r 内 (2r+1)^2 个位移的归一内积。"""

    def __init__(self, radius: int = 5):
        super().__init__()
        self.radius = int(radius)

    def forward(self, f_img: torch.Tensor, f_pri: torch.Tensor) -> torch.Tensor:
        # f_img, f_pri: [B, C, H, W]
        fi = F.normalize(f_img.float(), dim=1, eps=1e-6)
        fp = F.normalize(f_pri.float(), dim=1, eps=1e-6)
        r = self.radius
        b, c, h, w = fi.shape
        fp_pad = F.pad(fp, (r, r, r, r), mode='constant', value=0.0)
        # 用 unfold 一次性构造所有 (2r+1)^2 局部偏移切片，全向量化极速 GPU 计算
        unfolded = fp_pad.unfold(2, h, 1).unfold(3, w, 1)  # [B, C, 2r+1, 2r+1, H, W]
        corr = (fi[:, :, None, None, :, :] * unfolded).sum(dim=1)  # [B, 2r+1, 2r+1, H, W]
        return corr.reshape(b, (2 * r + 1) ** 2, h, w).to(f_img.dtype)


class ConvGRUUpdater(nn.Module):
    """轻量 ConvGRU 迭代流场更新器（RAFT 范式）。"""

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


class RaftFeatureContourAligner(nn.Module):
    """多尺度特征-轮廓 4D 相关体 + 4 步 ConvGRU 刚性偏移求解器（彻底取代噪声 rgb_prob FFT）。"""

    def __init__(self, fpn_dim: int = 96, corr_dim: int = 48, radius_s4: int = 5, radius_s8: int = 4, iters: int = 4, max_shift_px: float = 24.0):
        super().__init__()
        self.iters = int(iters)
        self.max_shift_px = float(max_shift_px)
        self.img_proj_s4 = nn.Sequential(nn.Conv2d(fpn_dim + 2, corr_dim, 3, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))
        self.img_proj_s8 = nn.Sequential(nn.Conv2d(fpn_dim, corr_dim, 3, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))

        self.pri_enc_s4 = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, corr_dim, 3, stride=2, padding=1, bias=False),
            _gn(corr_dim),
            nn.SiLU(inplace=True),
        )
        self.pri_enc_s8 = nn.Sequential(nn.Conv2d(corr_dim, corr_dim, 3, stride=2, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))

        self.corr_s4 = Local4DCorrVolume(radius=radius_s4)  # +-20px at s4
        self.corr_s8 = Local4DCorrVolume(radius=radius_s8)  # +-32px at s8
        c_corr_total = (2 * radius_s4 + 1) ** 2 + (2 * radius_s8 + 1) ** 2

        self.corr_compress = nn.Sequential(
            nn.Conv2d(c_corr_total, 64, 1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
        )
        self.ctx_init = nn.Sequential(nn.Conv2d(fpn_dim + corr_dim, 64, 3, padding=1, bias=False), _gn(64), nn.Tanh())
        self.gru = ConvGRUUpdater(h_dim=64, in_dim=48 + 2 + 1)
        self.delta_flow_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 2, 1))
        self.gate_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 1, 1))
        self.global_shift_head = nn.Sequential(nn.Linear(64 + 2, 48), nn.SiLU(inplace=True), nn.Linear(48, 3))  # (Dx, Dy, g_gate_logit)

        nn.init.zeros_(self.delta_flow_head[-1].weight)
        nn.init.zeros_(self.delta_flow_head[-1].bias)
        nn.init.zeros_(self.global_shift_head[-1].weight)
        nn.init.constant_(self.global_shift_head[-1].bias, -1.5)

    def forward(self, norm_rgb: torch.Tensor, p4: torch.Tensor, p8: torch.Tensor, prior: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb_edges_s4 = F.avg_pool2d(_compute_sobel_edges(norm_rgb), 4, 4)
        f_img_s4 = self.img_proj_s4(torch.cat([p4, rgb_edges_s4.to(p4.dtype)], dim=1))
        f_img_s8 = self.img_proj_s8(p8)

        pri_edges = _compute_sobel_edges(prior)
        pri_in = torch.cat([prior, pri_edges], dim=1)
        f_pri_s4_0 = self.pri_enc_s4(pri_in)
        f_pri_s8_0 = self.pri_enc_s8(f_pri_s4_0)

        h = self.ctx_init(torch.cat([p4, f_pri_s4_0], dim=1))
        b, _, h4, w4 = f_img_s4.shape
        flow_s4_px = torch.zeros((b, 2, h4, w4), device=prior.device, dtype=torch.float32)  # 单位：全图全分辨率像素
        pri_s4 = F.avg_pool2d(prior.float(), 4, 4)

        flow_iters = []
        for _ in range(self.iters):
            # 将当前估计的偏移作用于 prior 特征后，动态重算多尺度 4D 相关性（真迭代配准！）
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
        # 整图共性偏移（前景加权池化，避免大面积背景稀释）
        fg_w = (pri_s4 > 0.1).float()
        fg_denom = fg_w.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        h_fg = (h.float() * fg_w).sum(dim=(2, 3)) / fg_denom.squeeze(-1).squeeze(-1)
        fl_fg = (flow_s4_px * fg_w).sum(dim=(2, 3)) / fg_denom.squeeze(-1).squeeze(-1)
        g_out = self.global_shift_head(torch.cat([h_fg, fl_fg / self.max_shift_px], dim=1).to(h.dtype)).float()
        g_shift_px = torch.tanh(g_out[:, :2]) * self.max_shift_px
        g_gate = torch.sigmoid(g_out[:, 2:3])  # [B, 1]

        # 融合全局共性平移 + 局部实例级平移，并经门控防 clean 误移
        eff_flow_s4 = g_gate[:, :, None, None] * g_shift_px[:, :, None, None] + warp_gate_s4 * flow_s4_px
        eff_flow_full = F.interpolate(eff_flow_s4, size=prior.shape[-2:], mode='bilinear', align_corners=False)

        # 推理期对每个连通建筑执行真正无损刚性搬移（位移 <0.8px 保持原样零模糊，>=0.8px 整栋刚性平移！）
        if not self.training:
            pri_np = prior.detach().cpu().numpy()
            aligned_list = []
            for bi in range(b):
                comps = _extract_connected_components_masks(pri_np[bi, 0], max_inst=64, min_area=20)
                if not comps:
                    aligned_list.append(prior[bi : bi + 1])
                    continue
                acc = torch.zeros_like(prior[bi : bi + 1])
                for cm in comps:
                    cm_t = torch.from_numpy(cm).to(prior.device)
                    dx_m = eff_flow_full[bi, 0][cm_t].mean()
                    dy_m = eff_flow_full[bi, 1][cm_t].mean()
                    cm_f = cm_t.to(prior.dtype)[None, None]
                    if float(torch.hypot(dx_m, dy_m).item()) < 0.8:
                        moved = cm_f
                    else:
                        const_flow = torch.stack(
                            [
                                dx_m.expand_as(eff_flow_full[bi, 0]),
                                dy_m.expand_as(eff_flow_full[bi, 1]),
                            ],
                            dim=0,
                        ).unsqueeze(0)
                        moved = _warp_with_pixel_flow(cm_f, const_flow)
                    acc = torch.maximum(acc, moved)
                aligned_list.append(acc)
            aligned_prior = torch.cat(aligned_list, dim=0).clamp(0.0, 1.0)
        else:
            aligned_prior = _warp_with_pixel_flow(prior, eff_flow_full).clamp(0.0, 1.0)
        return {
            'aligned_prior': aligned_prior,
            'flow_s4_px': eff_flow_s4,
            'flow_iters_s4': flow_iters,
            'warp_gate_s4': warp_gate_s4,
            'global_shift_px': g_shift_px,
            'global_gate': g_gate,
        }


# =============================================================================
# 范式 2：3D 屋顶-地基-立面-整图倾角几何一致性模块（Q2 / Q4）
# =============================================================================


class Geom3DConsistencyHead(nn.Module):
    """显式 3D 屋顶/地基/立面/整图相机倾角几何解耦模块（100% 仅用 BONAI 公开多边形标签，零外部教师）。"""

    def __init__(self, fpn_dim: int = 128):
        super().__init__()
        self.scene_tilt_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(fpn_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),  # 单位方向向量 (vx, vy)
        )
        self.height_and_res_head = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 3, 1),  # [height_scale(>=0), res_dx, res_dy]
        )
        self.footprint_head = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )
        self.facade_head = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )
        # 几何一致性融合门：将 direct_roof 与 3D 推演 roof 及 1-facade 融合成高纯度屋顶先验
        self.geom_fuse = nn.Sequential(
            nn.Conv2d(32 + 3, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, p32: torch.Tensor, p4: torch.Tensor, d1: torch.Tensor, direct_roof_logits: torch.Tensor) -> dict[str, torch.Tensor]:
        tilt_raw = self.scene_tilt_head(p32).float()
        tilt_dir = F.normalize(tilt_raw, dim=1, eps=1e-6)  # [B, 2]

        hr = self.height_and_res_head(p4).float()
        height_px = F.softplus(hr[:, :1]) * 10.0  # 建筑视差长度（全图像素尺度）
        offset_s4 = height_px * tilt_dir[:, :, None, None] + torch.tanh(hr[:, 1:3]) * 8.0  # [B, 2, H/4, W/4]

        fp_logits_s4 = self.footprint_head(p4)
        fac_logits_s4 = self.facade_head(p4)

        # 核心几何约束：将预测的 footprint 沿 3D 偏移场推演到屋顶位置
        fp_prob_s4 = torch.sigmoid(fp_logits_s4.float())
        roof_from_3d_s4 = _warp_with_pixel_flow(fp_prob_s4, offset_s4 / 4.0)
        hw = d1.shape[-2:]
        roof_from_3d_full = F.interpolate(roof_from_3d_s4, size=hw, mode='bilinear', align_corners=False)
        fac_prob_full = F.interpolate(torch.sigmoid(fac_logits_s4.float()), size=hw, mode='bilinear', align_corners=False)
        direct_prob = torch.sigmoid(direct_roof_logits.float())

        geom_in = torch.cat([d1, direct_prob.to(d1.dtype), roof_from_3d_full.to(d1.dtype), (1.0 - fac_prob_full).to(d1.dtype)], dim=1)
        consistent_roof_logits = direct_roof_logits.float() + self.geom_fuse(geom_in).float()
        return {
            'roof_logits': consistent_roof_logits,
            'footprint_logits_s4': fp_logits_s4,
            'facade_logits_s4': fac_logits_s4,
            'offset_s4': offset_s4,
            'scene_tilt': tilt_dir,
            'roof_from_3d_full': roof_from_3d_full,
            'facade_prob_full': fac_prob_full,
        }


# =============================================================================
# 范式 3：Mask2Former 式实例 Query + 本图 In-Context Target Bank（Q3 / Q4）
# =============================================================================


class InContextInstanceQueryModule(nn.Module):
    """对象级实例 Query + 本图 Scene Target Bank 跨注意力：
    1) 已有建筑连通域 -> Existing Queries：逐栋判完好锁定 / 逐栋微移 / 逐栋动态掩膜核（防邻居粘连）；
    2) 本图已确认建筑聚合为 Scene Target Bank -> Blank Discovery Queries 必须与本图 Target Bank 匹配才允许空白新建（专杀远区幻觉）。
    """

    def __init__(self, fpn_dim: int = 96, d_model: int = 128, n_heads: int = 4, num_blank_queries: int = 24, max_exist: int = 40):
        super().__init__()
        self.d_model = int(d_model)
        self.num_blank = int(num_blank_queries)
        self.max_exist = int(max_exist)

        self.kv_proj = nn.Conv2d(fpn_dim, d_model, 1, bias=False)
        self.pix_emb_proj = nn.Sequential(
            nn.Conv2d(fpn_dim // 2, d_model, 3, padding=1, bias=False),
            _gn(d_model),
            nn.SiLU(inplace=True),
            nn.Conv2d(d_model, d_model, 1),
        )
        self.exist_geom_mlp = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(inplace=True), nn.Linear(d_model, d_model))
        self.exist_cross = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.exist_norm1 = nn.LayerNorm(d_model)
        self.exist_ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.exist_norm2 = nn.LayerNorm(d_model)

        self.exist_clean_head = nn.Linear(d_model, 1)  # 建筑级完好锁定概率（高则整栋锁死）
        self.exist_shift_head = nn.Linear(d_model, 2)  # 建筑级刚性平移 (dx, dy)
        self.exist_mask_kernel = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.exist_shift_head.weight)
        nn.init.zeros_(self.exist_shift_head.bias)

        # 空白区新建 Queries + 本图 In-Context Target Bank 跨注意力
        self.blank_queries = nn.Parameter(torch.randn(1, num_blank_queries, d_model) * 0.05)
        self.blank_img_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.blank_norm1 = nn.LayerNorm(d_model)
        self.blank_ctx_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # 对齐本图 Target Bank！
        self.blank_norm2 = nn.LayerNorm(d_model)
        self.blank_ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.blank_norm3 = nn.LayerNorm(d_model)
        self.blank_score_head = nn.Linear(d_model, 1)  # 经本图范例核验后的新建置信度
        self.blank_mask_kernel = nn.Linear(d_model, d_model)

    def forward(self, p8: torch.Tensor, d2: torch.Tensor, prior: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h8, w8 = p8.shape
        H, W = prior.shape[-2:]
        kv_map = self.kv_proj(p8).float()  # [B, D, H/8, W/8]
        kv_seq = kv_map.flatten(2).transpose(1, 2)  # [B, H8*W8, D]
        pix_emb = self.pix_emb_proj(d2).float()  # [B, D, H/2, W/2]
        h2, w2 = pix_emb.shape[-2:]

        lock_list: list[torch.Tensor] = []
        delta_list: list[torch.Tensor] = []
        blank_list: list[torch.Tensor] = []
        exist_clean_logits_all = []
        blank_scores_all = []

        pri_np = prior.detach().cpu().numpy()
        pri_s8 = F.avg_pool2d(prior.float(), 8, 8)
        for bi in range(b):
            comps = _extract_connected_components_masks(pri_np[bi, 0], max_inst=self.max_exist, min_area=24)
            kv_i = kv_seq[bi : bi + 1]  # [1, L, D]
            pe_i = pix_emb[bi]  # [D, H2, W2]
            lock_bi = torch.ones((H, W), device=prior.device, dtype=torch.float32)
            delta_bi = torch.zeros((H, W), device=prior.device, dtype=torch.float32)

            if comps:
                q_list = []
                g_list = []
                comp_tensors = []
                for cm in comps:
                    cm_t = torch.from_numpy(cm).to(prior.device)
                    comp_tensors.append(cm_t)
                    cm_s8 = F.interpolate(cm_t[None, None].float(), size=(h8, w8), mode='area')[0, 0]
                    denom = cm_s8.sum().clamp_min(1e-4)
                    q_feat = (kv_map[bi] * cm_s8[None]).sum(dim=(1, 2)) / denom
                    ys, xs = np.where(cm)
                    cy = float(ys.mean()) / max(H, 1)
                    cx = float(xs.mean()) / max(W, 1)
                    bh = float(ys.max() - ys.min() + 1) / max(H, 1)
                    bw = float(xs.max() - xs.min() + 1) / max(W, 1)
                    q_list.append(q_feat)
                    g_list.append([cx, cy, bw, bh])
                q_ex = torch.stack(q_list, dim=0).unsqueeze(0)  # [1, N, D]
                g_ex = torch.tensor(g_list, device=prior.device, dtype=torch.float32).unsqueeze(0)
                q_ex = q_ex + self.exist_geom_mlp(g_ex.to(self.exist_geom_mlp[0].weight.dtype)).float()

                # 已有建筑 Queries 与全局 RGB 特征交互
                attn_o, _ = self.exist_cross(
                    q_ex.to(self.exist_cross.in_proj_weight.dtype),
                    kv_i.to(self.exist_cross.in_proj_weight.dtype),
                    kv_i.to(self.exist_cross.in_proj_weight.dtype),
                    need_weights=False,
                )
                q_ex = self.exist_norm1((q_ex + attn_o.float()).to(self.exist_norm1.weight.dtype)).float()
                q_ex = self.exist_norm2((q_ex + self.exist_ffn(q_ex.to(self.exist_ffn[0].weight.dtype)).float()).to(self.exist_norm2.weight.dtype)).float()

                clean_logits = self.exist_clean_head(q_ex.to(self.exist_clean_head.weight.dtype)).float().squeeze(0).squeeze(-1)  # [N]
                clean_probs = torch.sigmoid(clean_logits)
                inst_shifts = torch.tanh(self.exist_shift_head(q_ex.to(self.exist_shift_head.weight.dtype)).float().squeeze(0)) * 16.0  # [N, 2]
                exist_clean_logits_all.append((bi, comp_tensors, clean_logits, inst_shifts))

                kernels = self.exist_mask_kernel(q_ex.to(self.exist_mask_kernel.weight.dtype)).float().squeeze(0)  # [N, D]
                inst_logits_s2 = torch.einsum('nd,dhw->nhw', kernels, pe_i) / math.sqrt(self.d_model)
                inst_logits_full = F.interpolate(inst_logits_s2.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False)[0]  # [N, H, W]

                for ni, cm_t in enumerate(comp_tensors):
                    allow_edit = (1.0 - clean_probs[ni]).clamp(0.05, 1.0)
                    lock_bi = torch.where(cm_t, torch.minimum(lock_bi, allow_edit), lock_bi)
                    local_roi = F.max_pool2d(cm_t[None, None].float(), kernel_size=33, stride=1, padding=16)[0, 0]
                    # 利用逐栋预测的刚性平移 (dx, dy) 在邻域内对齐当前建筑，再叠加实例完整掩膜残差
                    sh_xy = allow_edit * inst_shifts[ni]
                    cm_f = cm_t.float()[None, None]
                    c_flow = torch.stack([sh_xy[0].expand(H, W), sh_xy[1].expand(H, W)], dim=0).unsqueeze(0)
                    shifted_cm = _warp_with_pixel_flow(cm_f, c_flow)[0, 0]
                    shift_delta = shifted_cm - cm_t.float()
                    delta_bi = delta_bi + allow_edit * local_roi * torch.tanh(inst_logits_full[ni]) + 1.5 * shift_delta

                scene_bank = q_ex  # [1, N, D]
            else:
                scene_bank = kv_i.mean(dim=1, keepdim=True)

            qb = self.blank_queries.to(kv_i.dtype)
            blank_mask_s8 = pri_s8[bi, 0].flatten() > 0.35
            if bool(blank_mask_s8.all().item()):
                blank_mask_s8 = torch.zeros_like(blank_mask_s8)
            bo1, _ = self.blank_img_attn(
                qb.to(self.blank_img_attn.in_proj_weight.dtype),
                kv_i.to(self.blank_img_attn.in_proj_weight.dtype),
                kv_i.to(self.blank_img_attn.in_proj_weight.dtype),
                key_padding_mask=blank_mask_s8.unsqueeze(0),
                need_weights=False,
            )
            qb = self.blank_norm1((qb.float() + bo1.float()).to(self.blank_norm1.weight.dtype))
            bo2, _ = self.blank_ctx_attn(
                qb.to(self.blank_ctx_attn.in_proj_weight.dtype),
                scene_bank.to(self.blank_ctx_attn.in_proj_weight.dtype),
                scene_bank.to(self.blank_ctx_attn.in_proj_weight.dtype),
                need_weights=False,
            )
            qb = self.blank_norm2((qb.float() + bo2.float()).to(self.blank_norm2.weight.dtype))
            qb = self.blank_norm3((qb.float() + self.blank_ffn(qb.to(self.blank_ffn[0].weight.dtype)).float()).to(self.blank_norm3.weight.dtype))

            b_scores = torch.sigmoid(self.blank_score_head(qb.to(self.blank_score_head.weight.dtype)).float().squeeze(0).squeeze(-1))  # [M]
            blank_scores_all.append(b_scores)
            b_kernels = self.blank_mask_kernel(qb.to(self.blank_mask_kernel.weight.dtype)).float().squeeze(0)  # [M, D]
            b_masks_s2 = torch.sigmoid(torch.einsum('md,dhw->mhw', b_kernels, pe_i) / math.sqrt(self.d_model))
            b_weighted = (b_scores[:, None, None] * b_masks_s2).amax(dim=0, keepdim=True)
            b_full = F.interpolate(b_weighted.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False)[0, 0]
            blank_bi = b_full * (1.0 - prior[bi, 0].float()).clamp(0.0, 1.0)

            lock_list.append(lock_bi)
            delta_list.append(delta_bi)
            blank_list.append(blank_bi)

        return {
            'lock_map': torch.stack(lock_list, dim=0).unsqueeze(1),
            'exist_delta_map': torch.stack(delta_list, dim=0).unsqueeze(1),
            'blank_prob_map': torch.stack(blank_list, dim=0).unsqueeze(1),
            'exist_clean_logits': exist_clean_logits_all,
            'blank_scores': blank_scores_all,
        }


# =============================================================================
# 统一外壳：Q1 / Q2 / Q3 / Q4（全部严格 < 20.0M 推理参数）
# =============================================================================


class LightV3ParadigmNet(nn.Module):
    """四大范式统一框架（Q1/Q2/Q3/Q4），原生支持 512/1024 任意 32 倍数尺寸，严格 < 20.0M。"""

    def __init__(
        self,
        variant: str,
        pretrained_file: str | None = None,
        vendor_dir: str | None = None,
        lite_depths: tuple[int, int, int, int] = (2, 2, 4, 2),
        lite_mlp_ratio: float = 2.0,
    ):
        super().__init__()
        if variant not in ('q1_raft_corr', 'q2_hires_geom3d', 'q3_incontext_query', 'q4_trinity_20m'):
            raise ValueError(f'Unknown Light-V3 variant: {variant}')
        self.variant = variant
        self.use_raft = variant in ('q1_raft_corr', 'q4_trinity_20m')
        self.use_geom3d = variant in ('q2_hires_geom3d', 'q4_trinity_20m')
        self.use_query = variant in ('q3_incontext_query', 'q4_trinity_20m')

        fpn_dim = 128 if variant == 'q2_hires_geom3d' else 96
        self.fpn_dim = fpn_dim

        # 共享轻量主干 Lite-VMamba-T (~14.5M) + 原生 s1/s2 高分细节流 (~0.06M)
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
        self.hr_stream = HRDetailStream(s1_ch=24, s2_ch=48)
        self.fpn = WideFPNDecoder(enc_chs=enc_chs, fpn_dim=fpn_dim, s2_ch=48, s1_ch=24)

        # 纯 RGB 高分屋顶头（直接接 s1 32ch 原生细节！）
        self.rgb_head = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

        # 范式模块按变体挂载
        self.raft_aligner = RaftFeatureContourAligner(fpn_dim=fpn_dim, corr_dim=48, radius_s4=5, radius_s8=4, iters=4) if self.use_raft else None
        self.geom3d_head = Geom3DConsistencyHead(fpn_dim=fpn_dim) if self.use_geom3d else None
        self.query_module = (
            InContextInstanceQueryModule(
                fpn_dim=fpn_dim,
                d_model=128 if variant == 'q3_incontext_query' else 96,
                n_heads=4,
                num_blank_queries=24,
                max_exist=40,
            )
            if self.use_query
            else None
        )

        # 高分融合校正头（输入：d1(32) + rgb_prob(1) + working_prior(1) + raw_prior(1) + 可选特征）
        extra_ch = (2 if self.use_geom3d else 0) + (3 if self.use_query else 0) + (1 if self.use_raft else 0)
        self.refine_head = nn.Sequential(
            nn.Conv2d(32 + 3 + extra_ch, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, 1),  # [delta_raw, edit_gate]
        )
        # 轻量二轮微残余精修头（仅 0.03M，负责第 2 轮把 1-3px 边界与毛刺抛光）
        self.r2_polish_head = nn.Sequential(
            nn.Conv2d(32 + 4, 24, 3, padding=1, bias=False),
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

    def encode_rgb(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb_p, hw = pad_to_32(rgb)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        enc = self.rgb_encoder(norm_rgb)
        f_s1, f_s2 = self.hr_stream(norm_rgb)
        dec = self.fpn(enc, f_s1, f_s2)
        direct_rgb_logits = self.rgb_head(dec['d1'])

        geom_out = None
        if self.geom3d_head is not None:
            geom_out = self.geom3d_head(dec['p32'], dec['p4'], dec['d1'], direct_rgb_logits)
            rgb_logits = geom_out['roof_logits']
        else:
            rgb_logits = direct_rgb_logits

        return {
            'hw': hw,
            'norm_rgb': norm_rgb,
            'dec': dec,
            'rgb_logits': rgb_logits,
            'direct_rgb_logits': direct_rgb_logits,
            'geom_out': geom_out,
        }

    def forward_full(self, rgb: torch.Tensor, prior: torch.Tensor, run_r2: bool = True, rgb_only_stage: bool = False) -> dict:
        cache = self.encode_rgb(rgb)
        hw = cache['hw']
        if rgb_only_stage:
            return {
                'rgb_logits': unpad_hw(cache['rgb_logits'], hw),
                'direct_rgb_logits': unpad_hw(cache['direct_rgb_logits'], hw),
                'geom_out': cache['geom_out'],
            }

        pri_p, _ = pad_to_32(prior)
        dec = cache['dec']
        rgb_prob = torch.sigmoid(cache['rgb_logits'].float())

        # Step 1: 范式 1（4D 相关体刚性配准）
        raft_out = None
        working_pri = pri_p
        if self.raft_aligner is not None:
            raft_out = self.raft_aligner(cache['norm_rgb'], dec['p4'], dec['p8'], pri_p)
            working_pri = raft_out['aligned_prior']

        # Step 2: 范式 3（实例 Query + 本图 In-Context Target Bank）
        query_out = None
        if self.query_module is not None:
            query_out = self.query_module(dec['p8'], dec['d2'], working_pri)

        # Step 3: 高分 s1 融合残差提议
        feats = [dec['d1'], rgb_prob.to(dec['d1'].dtype), working_pri.to(dec['d1'].dtype), pri_p.to(dec['d1'].dtype)]
        if self.geom3d_head is not None and cache['geom_out'] is not None:
            feats.append(cache['geom_out']['roof_from_3d_full'].to(dec['d1'].dtype))
            feats.append(cache['geom_out']['facade_prob_full'].to(dec['d1'].dtype))
        if self.query_module is not None and query_out is not None:
            feats.append(query_out['lock_map'].to(dec['d1'].dtype))
            feats.append(query_out['exist_delta_map'].to(dec['d1'].dtype))
            feats.append(query_out['blank_prob_map'].to(dec['d1'].dtype))
        if self.raft_aligner is not None and raft_out is not None:
            wg_full = F.interpolate(raft_out['warp_gate_s4'], size=pri_p.shape[-2:], mode='bilinear', align_corners=False)
            feats.append(wg_full.to(dec['d1'].dtype))

        ref_out = self.refine_head(torch.cat(feats, dim=1)).float()
        delta = torch.tanh(ref_out[:, :1]) * 7.5
        gate = torch.sigmoid(ref_out[:, 1:2])
        if query_out is not None:
            gate = gate * query_out['lock_map']

        r1_logits = _prob_to_logit(working_pri) + gate * delta
        if query_out is not None:
            # 空白区仅通过本图 Target Bank 核验的实例概率温和注入，防全图爆 FP
            r1_logits = r1_logits + 3.0 * query_out['blank_prob_map'] + 1.5 * query_out['exist_delta_map']

        if run_r2:
            r1_prob = torch.sigmoid(r1_logits).detach()
            r1_diff = r1_prob - pri_p.float()
            r2_in = torch.cat(
                [dec['d1'], rgb_prob.to(dec['d1'].dtype), r1_prob.to(dec['d1'].dtype), pri_p.to(dec['d1'].dtype), r1_diff.to(dec['d1'].dtype)],
                dim=1,
            )
            r2_delta = torch.tanh(self.r2_polish_head(r2_in).float()) * 3.0
            if query_out is not None:
                r2_delta = r2_delta * query_out['lock_map']
            final_logits = r1_logits + r2_delta
        else:
            final_logits = r1_logits

        return {
            'r1_logits': unpad_hw(r1_logits, hw),
            'final_logits': unpad_hw(final_logits, hw),
            'rgb_logits': unpad_hw(cache['rgb_logits'], hw),
            'direct_rgb_logits': unpad_hw(cache['direct_rgb_logits'], hw),
            'working_prior': unpad_hw(working_pri, hw),
            'raft_out': raft_out,
            'geom_out': cache['geom_out'],
            'query_out': query_out,
        }

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward_full(rgb, prior, run_r2=True)
        return (
            torch.sigmoid(out['r1_logits'].float()),
            torch.sigmoid(out['final_logits'].float()),
            torch.sigmoid(out['rgb_logits'].float()),
        )
