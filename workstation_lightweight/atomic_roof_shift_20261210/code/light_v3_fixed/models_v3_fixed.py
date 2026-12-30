"""Light-V3 修复版（Q1–Q4，全系推理参数 < 20.0M，零蒸馏、零教师、严格原生 1024 与 512，无动态缩放）。

保留原 Q1–Q4 四大范式边界（不含背景剥离，与纯净背景剥离独立对照），并合入 5 项高收益代码修复：
1. 复用 Lite-VMamba-T 预训练 stem_s2 (48ch) 进 HRDetailStream + 零初始化 StyleAdaptiveFiLM；
2. 4D 相关体改为行分块低显存 FastLocal4DCorrVolume（1024 显存降 >10x，数学逐位等价），eval 刚性搬移防 clean 抖动且保留全量连通域；
3. Q3/Q4 的 exist_clean_head 改看 [p8, prior_s8, rgb_s8, |prior_s8 - rgb_s8|] 分歧特征（不再盲池化纯 RGB）；
4. 根治 Q3/Q4 空白区 logit 死锁（旧版 -3.89 + 3.0 = -0.89 永远翻不过 0.5 -> 改为可满幅翻转的 blank_inject）；
5. predict_prob 返回 working_prior，供 3 动作门控锚定对齐后的掩膜（不再把搬移后的屋顶当远区误杀）。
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


class HRDetailStreamV2(nn.Module):
    """原生 s1 (1/1) + 融合预训练 stem_s2 (48ch) 的高分细节流。"""

    def __init__(self, s1_ch: int = 24, s2_ch: int = 48, stem_s2_ch: int = 48):
        super().__init__()
        self.s1_block = nn.Sequential(
            nn.Conv2d(5, s1_ch, 3, padding=1, bias=False),
            _gn(s1_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(s1_ch, s1_ch, 3, padding=1, groups=s1_ch, bias=False),
            nn.Conv2d(s1_ch, s1_ch, 1, bias=False),
            _gn(s1_ch),
            nn.SiLU(inplace=True),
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
            nn.Conv2d(s2_ch, s2_ch, 3, padding=1, groups=s2_ch, bias=False),
            nn.Conv2d(s2_ch, s2_ch, 1, bias=False),
            _gn(s2_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, norm_rgb: torch.Tensor, stem_s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f_s1 = self.s1_block(torch.cat([norm_rgb, _compute_sobel_edges(norm_rgb)], dim=1))
        d_s2 = self.s1_to_s2(f_s1)
        if stem_s2.shape[-2:] != d_s2.shape[-2:]:
            stem_s2 = F.interpolate(stem_s2, size=d_s2.shape[-2:], mode='bilinear', align_corners=False)
        f_s2 = self.s2_fuse(torch.cat([d_s2, stem_s2.to(d_s2.dtype)], dim=1))
        return f_s1, f_s2


class StyleAdaptiveFiLM(nn.Module):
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


class WideFPNDecoder(nn.Module):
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

        self.fuse_s2 = nn.Sequential(nn.Conv2d(fpn_dim + s2_ch, fpn_dim // 2, 3, padding=1, bias=False), _gn(fpn_dim // 2), nn.SiLU(inplace=True))
        self.fuse_s1 = nn.Sequential(nn.Conv2d(fpn_dim // 2 + s1_ch, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True))
        self.style_film = StyleAdaptiveFiLM(in_dim=fpn_dim, s4_dim=fpn_dim, d1_dim=32)

    def forward(self, enc_feats: list[torch.Tensor], f_s1: torch.Tensor, f_s2: torch.Tensor) -> dict[str, torch.Tensor]:
        p32 = self.lat32(enc_feats[5])
        p16 = self.smooth16(self.lat16(enc_feats[4]) + F.interpolate(p32, size=enc_feats[4].shape[-2:], mode='bilinear', align_corners=False))
        p8 = self.smooth8(self.lat8(enc_feats[3]) + F.interpolate(p16, size=enc_feats[3].shape[-2:], mode='bilinear', align_corners=False))
        p4 = self.smooth4(self.lat4(enc_feats[2]) + F.interpolate(p8, size=enc_feats[2].shape[-2:], mode='bilinear', align_corners=False))
        g4, b4, g1, b1 = self.style_film(p32)
        p4 = p4 * (1.0 + g4.to(p4.dtype)) + b4.to(p4.dtype)
        d2 = self.fuse_s2(torch.cat([F.interpolate(p4, size=f_s2.shape[-2:], mode='bilinear', align_corners=False), f_s2], dim=1))
        d1 = self.fuse_s1(torch.cat([F.interpolate(d2, size=f_s1.shape[-2:], mode='bilinear', align_corners=False), f_s1], dim=1))
        d1 = d1 * (1.0 + g1.to(d1.dtype)) + b1.to(d1.dtype)
        return {'p32': p32, 'p16': p16, 'p8': p8, 'p4': p4, 'd2': d2, 'd1': d1}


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


class RaftFeatureContourAligner(nn.Module):
    """Q1 / Q4: 多尺度特征-轮廓低显存 4D 相关体 + 4 步 ConvGRU 刚性配准（修复 clean 抖动与连通域截断）。"""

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
        self.corr_s4 = FastLocal4DCorrVolume(radius=radius_s4)
        self.corr_s8 = FastLocal4DCorrVolume(radius=radius_s8)
        c_corr = (2 * radius_s4 + 1) ** 2 + (2 * radius_s8 + 1) ** 2
        self.corr_compress = nn.Sequential(
            nn.Conv2d(c_corr, 64, 1, bias=False),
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
        self.global_shift_head = nn.Sequential(nn.Linear(64 + 2, 48), nn.SiLU(inplace=True), nn.Linear(48, 3))
        nn.init.zeros_(self.delta_flow_head[-1].weight)
        nn.init.zeros_(self.delta_flow_head[-1].bias)
        nn.init.zeros_(self.global_shift_head[-1].weight)
        nn.init.constant_(self.global_shift_head[-1].bias, -2.0)

    def forward(self, norm_rgb: torch.Tensor, p4: torch.Tensor, p8: torch.Tensor, prior: torch.Tensor, alignment_policy=None) -> dict[str, torch.Tensor]:
        rgb_edges_s4 = F.avg_pool2d(_compute_sobel_edges(norm_rgb), 4, 4)
        f_img_s4 = self.img_proj_s4(torch.cat([p4, rgb_edges_s4.to(p4.dtype)], dim=1))
        f_img_s8 = self.img_proj_s8(p8)
        f_pri_s4_0 = self.pri_enc_s4(torch.cat([prior, _compute_sobel_edges(prior)], dim=1))
        f_pri_s8_0 = self.pri_enc_s8(f_pri_s4_0)

        h = self.ctx_init(torch.cat([p4, f_pri_s4_0], dim=1))
        b, _, h4, w4 = f_img_s4.shape
        flow_s4_px = torch.zeros((b, 2, h4, w4), device=prior.device, dtype=torch.float32)
        pri_s4 = F.avg_pool2d(prior.float(), 4, 4)

        flow_iters = []
        for _ in range(self.iters):
            f_pri_s4_w = _warp_with_pixel_flow(f_pri_s4_0, flow_s4_px / 4.0)
            f_pri_s8_w = _warp_with_pixel_flow(f_pri_s8_0, F.avg_pool2d(flow_s4_px, 2, 2) / 8.0)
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

        dense_aligned = None
        if alignment_policy is not None:
            aligned_prior = alignment_policy(prior, eff_flow_full, wg_full)
            if self.training:
                dense_aligned = _warp_with_pixel_flow(prior, eff_flow_full).clamp(0.0, 1.0)
        elif not self.training:
            pri_np = prior.detach().cpu().numpy()
            aligned_list = []
            for bi in range(b):
                comps, rem_mask = _extract_connected_components_masks(pri_np[bi, 0], max_inst=80, min_area=16)
                if not comps and not rem_mask.any():
                    aligned_list.append(prior[bi : bi + 1])
                    continue
                acc = torch.zeros_like(prior[bi : bi + 1])
                g_act = float(g_gate[bi, 0].item())
                for cm in comps:
                    cm_t = torch.from_numpy(cm).to(prior.device)
                    dx_m = eff_flow_full[bi, 0][cm_t].mean()
                    dy_m = eff_flow_full[bi, 1][cm_t].mean()
                    wg_m = float(wg_full[bi, 0][cm_t].mean().item())
                    cm_f = cm_t.to(prior.dtype)[None, None]
                    if float(torch.hypot(dx_m, dy_m).item()) < 1.0 or (max(wg_m, g_act) < 0.25):
                        moved = cm_f
                    else:
                        const_flow = torch.stack([dx_m.expand_as(eff_flow_full[bi, 0]), dy_m.expand_as(eff_flow_full[bi, 1])], dim=0).unsqueeze(0)
                        moved = _warp_with_pixel_flow(cm_f, const_flow)
                    acc = torch.maximum(acc, moved)
                if rem_mask.any():
                    acc = torch.maximum(acc, torch.from_numpy(rem_mask).to(prior.device, dtype=prior.dtype)[None, None])
                aligned_list.append(acc)
            aligned_prior = torch.cat(aligned_list, dim=0).clamp(0.0, 1.0)
        else:
            aligned_prior = _warp_with_pixel_flow(prior, eff_flow_full).clamp(0.0, 1.0)

        return {
            'aligned_prior': aligned_prior,
            'dense_aligned_prior': dense_aligned,
            'flow_s4_px': eff_flow_s4,
            'flow_iters_s4': flow_iters,
            'warp_gate_s4': warp_gate_s4,
            'global_shift_px': g_shift_px,
            'global_gate': g_gate,
        }


class Geom3DConsistencyHead(nn.Module):
    def __init__(self, fpn_dim: int = 128):
        super().__init__()
        self.scene_tilt_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(fpn_dim, 64), nn.SiLU(inplace=True), nn.Linear(64, 2))
        self.height_and_res_head = nn.Sequential(nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False), _gn(64), nn.SiLU(inplace=True), nn.Conv2d(64, 3, 1))
        self.footprint_head = nn.Sequential(nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False), _gn(64), nn.SiLU(inplace=True), nn.Conv2d(64, 1, 1))
        self.facade_head = nn.Sequential(nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False), _gn(64), nn.SiLU(inplace=True), nn.Conv2d(64, 1, 1))
        self.geom_fuse = nn.Sequential(nn.Conv2d(32 + 3, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 1, 1))

    def forward(self, p32: torch.Tensor, p4: torch.Tensor, d1: torch.Tensor, direct_roof_logits: torch.Tensor) -> dict[str, torch.Tensor]:
        tilt_dir = F.normalize(self.scene_tilt_head(p32).float(), dim=1, eps=1e-6)
        hr = self.height_and_res_head(p4).float()
        offset_s4 = F.softplus(hr[:, :1]) * 10.0 * tilt_dir[:, :, None, None] + torch.tanh(hr[:, 1:3]) * 8.0
        fp_logits_s4 = self.footprint_head(p4)
        fac_logits_s4 = self.facade_head(p4)
        roof_from_3d_s4 = _warp_with_pixel_flow(torch.sigmoid(fp_logits_s4.float()), offset_s4 / 4.0)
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


class InContextInstanceQueryModuleFixed(nn.Module):
    """Q3 / Q4 修复版：
    1) 已有实例 Query 显式融入 [p8, prior_s8, rgb_s8, |prior_s8 - rgb_s8|] 分歧特征（不再盲看纯 RGB）；
    2) 空白新建分支与本图 Scene Target Bank 交叉核验后输出满幅概率图 blank_prob_map。
    """

    def __init__(self, fpn_dim: int = 96, d_model: int = 128, n_heads: int = 4, num_blank_queries: int = 24, max_exist: int = 40):
        super().__init__()
        self.d_model = int(d_model)
        self.num_blank = int(num_blank_queries)
        self.max_exist = int(max_exist)

        self.kv_proj = nn.Conv2d(fpn_dim, d_model, 1, bias=False)
        self.disagree_proj = nn.Sequential(nn.Conv2d(fpn_dim + 3, d_model, 3, padding=1, bias=False), _gn(d_model), nn.SiLU(inplace=True))
        self.pix_emb_proj = nn.Sequential(nn.Conv2d(fpn_dim // 2, d_model, 3, padding=1, bias=False), _gn(d_model), nn.SiLU(inplace=True), nn.Conv2d(d_model, d_model, 1))
        self.exist_geom_mlp = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(inplace=True), nn.Linear(d_model, d_model))
        self.exist_cross = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.exist_norm1 = nn.LayerNorm(d_model)
        self.exist_ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.exist_norm2 = nn.LayerNorm(d_model)
        self.exist_clean_head = nn.Linear(d_model, 1)
        self.exist_shift_head = nn.Linear(d_model, 2)
        self.exist_mask_kernel = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.exist_shift_head.weight)
        nn.init.zeros_(self.exist_shift_head.bias)

        self.blank_queries = nn.Parameter(torch.randn(1, num_blank_queries, d_model) * 0.05)
        self.blank_img_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.blank_norm1 = nn.LayerNorm(d_model)
        self.blank_ctx_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.blank_norm2 = nn.LayerNorm(d_model)
        self.blank_ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.blank_norm3 = nn.LayerNorm(d_model)
        self.blank_score_head = nn.Linear(d_model, 1)
        self.blank_mask_kernel = nn.Linear(d_model, d_model)

    def forward(self, p8: torch.Tensor, d2: torch.Tensor, prior: torch.Tensor, rgb_prob: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h8, w8 = p8.shape
        H, W = prior.shape[-2:]
        pri_s8 = F.avg_pool2d(prior.float(), 8, 8)
        rgb_s8 = F.avg_pool2d(rgb_prob.float(), 8, 8)
        dis_s8 = (pri_s8 - rgb_s8).abs()
        kv_map = self.kv_proj(p8).float()
        dis_map = self.disagree_proj(torch.cat([p8, pri_s8.to(p8.dtype), rgb_s8.to(p8.dtype), dis_s8.to(p8.dtype)], dim=1)).float()
        kv_seq = kv_map.flatten(2).transpose(1, 2)
        pix_emb = self.pix_emb_proj(d2).float()

        lock_list, delta_list, blank_list = [], [], []
        exist_clean_logits_all, blank_scores_all = [], []
        pri_np = prior.detach().cpu().numpy()

        for bi in range(b):
            comps, _ = _extract_connected_components_masks(pri_np[bi, 0], max_inst=self.max_exist, min_area=24)
            kv_i = kv_seq[bi : bi + 1]
            pe_i = pix_emb[bi]
            lock_bi = torch.ones((H, W), device=prior.device, dtype=torch.float32)
            delta_bi = torch.zeros((H, W), device=prior.device, dtype=torch.float32)

            if comps:
                q_list, g_list, comp_tensors = [], [], []
                for cm in comps:
                    cm_t = torch.from_numpy(cm).to(prior.device)
                    comp_tensors.append(cm_t)
                    # 外扩 1 格 s8 (8px) 池化分歧特征，让 exist_clean_head 清楚看见邻边缺角与偏移！
                    cm_s8 = F.interpolate(cm_t[None, None].float(), size=(h8, w8), mode='area')
                    cm_s8_dil = F.max_pool2d(cm_s8, kernel_size=3, stride=1, padding=1)[0, 0]
                    denom = cm_s8_dil.sum().clamp_min(1e-4)
                    q_feat = (dis_map[bi] * cm_s8_dil[None]).sum(dim=(1, 2)) / denom
                    ys, xs = np.where(cm)
                    q_list.append(q_feat)
                    g_list.append([float(xs.mean()) / max(W, 1), float(ys.mean()) / max(H, 1), float(xs.max() - xs.min() + 1) / max(W, 1), float(ys.max() - ys.min() + 1) / max(H, 1)])
                q_ex = torch.stack(q_list, dim=0).unsqueeze(0)
                g_ex = torch.tensor(g_list, device=prior.device, dtype=torch.float32).unsqueeze(0)
                q_ex = q_ex + self.exist_geom_mlp(g_ex.to(self.exist_geom_mlp[0].weight.dtype)).float()

                attn_o, _ = self.exist_cross(q_ex.to(self.exist_cross.in_proj_weight.dtype), kv_i.to(self.exist_cross.in_proj_weight.dtype), kv_i.to(self.exist_cross.in_proj_weight.dtype), need_weights=False)
                q_ex = self.exist_norm1((q_ex + attn_o.float()).to(self.exist_norm1.weight.dtype)).float()
                q_ex = self.exist_norm2((q_ex + self.exist_ffn(q_ex.to(self.exist_ffn[0].weight.dtype)).float()).to(self.exist_norm2.weight.dtype)).float()

                clean_logits = self.exist_clean_head(q_ex.to(self.exist_clean_head.weight.dtype)).float().squeeze(0).squeeze(-1)
                clean_probs = torch.sigmoid(clean_logits)
                inst_shifts = torch.tanh(self.exist_shift_head(q_ex.to(self.exist_shift_head.weight.dtype)).float().squeeze(0)) * 16.0
                exist_clean_logits_all.append((bi, comp_tensors, clean_logits, inst_shifts))

                kernels = self.exist_mask_kernel(q_ex.to(self.exist_mask_kernel.weight.dtype)).float().squeeze(0)
                inst_logits_s2 = torch.einsum('nd,dhw->nhw', kernels, pe_i) / math.sqrt(self.d_model)
                inst_logits_full = F.interpolate(inst_logits_s2.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False)[0]

                for ni, cm_t in enumerate(comp_tensors):
                    allow_edit = (1.0 - clean_probs[ni]).clamp(0.05, 1.0)
                    lock_bi = torch.where(cm_t, torch.minimum(lock_bi, allow_edit), lock_bi)
                    local_roi = F.max_pool2d(cm_t[None, None].float(), kernel_size=33, stride=1, padding=16)[0, 0]
                    sh_xy = allow_edit * inst_shifts[ni]
                    c_flow = torch.stack([sh_xy[0].expand(H, W), sh_xy[1].expand(H, W)], dim=0).unsqueeze(0)
                    shifted_cm = _warp_with_pixel_flow(cm_t.float()[None, None], c_flow)[0, 0]
                    delta_bi = delta_bi + allow_edit * local_roi * torch.tanh(inst_logits_full[ni]) + 1.5 * (shifted_cm - cm_t.float())
                scene_bank = q_ex
            else:
                scene_bank = kv_i.mean(dim=1, keepdim=True)

            qb = self.blank_queries.to(kv_i.dtype)
            blank_mask_s8 = pri_s8[bi, 0].flatten() > 0.35
            if bool(blank_mask_s8.all().item()):
                blank_mask_s8 = torch.zeros_like(blank_mask_s8)
            bo1, _ = self.blank_img_attn(qb.to(self.blank_img_attn.in_proj_weight.dtype), kv_i.to(self.blank_img_attn.in_proj_weight.dtype), kv_i.to(self.blank_img_attn.in_proj_weight.dtype), key_padding_mask=blank_mask_s8.unsqueeze(0), need_weights=False)
            qb = self.blank_norm1((qb.float() + bo1.float()).to(self.blank_norm1.weight.dtype))
            bo2, _ = self.blank_ctx_attn(qb.to(self.blank_ctx_attn.in_proj_weight.dtype), scene_bank.to(self.blank_ctx_attn.in_proj_weight.dtype), scene_bank.to(self.blank_ctx_attn.in_proj_weight.dtype), need_weights=False)
            qb = self.blank_norm2((qb.float() + bo2.float()).to(self.blank_norm2.weight.dtype))
            qb = self.blank_norm3((qb.float() + self.blank_ffn(qb.to(self.blank_ffn[0].weight.dtype)).float()).to(self.blank_norm3.weight.dtype))

            b_scores = torch.sigmoid(self.blank_score_head(qb.to(self.blank_score_head.weight.dtype)).float().squeeze(0).squeeze(-1))
            blank_scores_all.append(b_scores)
            b_kernels = self.blank_mask_kernel(qb.to(self.blank_mask_kernel.weight.dtype)).float().squeeze(0)
            b_masks_s2 = torch.sigmoid(torch.einsum('md,dhw->mhw', b_kernels, pe_i) / math.sqrt(self.d_model))
            b_weighted = (b_scores[:, None, None] * b_masks_s2).amax(dim=0, keepdim=True)
            b_full = F.interpolate(b_weighted.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False)[0, 0]
            blank_list.append(b_full * (1.0 - prior[bi, 0].float()).clamp(0.0, 1.0))
            lock_list.append(lock_bi)
            delta_list.append(delta_bi)

        return {
            'lock_map': torch.stack(lock_list, dim=0).unsqueeze(1),
            'exist_delta_map': torch.stack(delta_list, dim=0).unsqueeze(1),
            'blank_prob_map': torch.stack(blank_list, dim=0).unsqueeze(1),
            'exist_clean_logits': exist_clean_logits_all,
            'blank_scores': blank_scores_all,
        }


class LightV3FixedNet(nn.Module):
    """修复版 Light-V3（Q1–Q4，全系 < 20.0M，不含背景剥离，原生 1024/512）。"""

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

        self.rgb_encoder = LiteVMambaTEncoder(depths=lite_depths, mlp_ratio=lite_mlp_ratio, vendor_dir=vendor_dir, pretrained_file=pretrained_file)
        enc_chs = (
            LiteVMambaTEncoder.out_channels[2],
            LiteVMambaTEncoder.out_channels[3],
            LiteVMambaTEncoder.out_channels[4],
            LiteVMambaTEncoder.out_channels[5],
        )
        self.hr_stream = HRDetailStreamV2(s1_ch=24, s2_ch=48, stem_s2_ch=48)
        self.fpn = WideFPNDecoder(enc_chs=enc_chs, fpn_dim=fpn_dim, s2_ch=48, s1_ch=24)
        self.rgb_head = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True), nn.Conv2d(32, 1, 1))

        self.raft_aligner = RaftFeatureContourAligner(fpn_dim=fpn_dim, corr_dim=48, radius_s4=5, radius_s8=4, iters=4) if self.use_raft else None
        self.alignment_policy = None
        self.geom3d_head = Geom3DConsistencyHead(fpn_dim=fpn_dim) if self.use_geom3d else None
        self.query_module = (
            InContextInstanceQueryModuleFixed(fpn_dim=fpn_dim, d_model=128 if variant == 'q3_incontext_query' else 96, n_heads=4, num_blank_queries=24, max_exist=40)
            if self.use_query
            else None
        )

        extra_ch = (2 if self.use_geom3d else 0) + (3 if self.use_query else 0) + (1 if self.use_raft else 0)
        self.refine_head = nn.Sequential(
            nn.Conv2d(32 + 3 + extra_ch, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 1),  # [delta_raw, edit_gate, blank_boost_raw]
        )
        self.r2_polish_head = nn.Sequential(nn.Conv2d(32 + 4, 24, 3, padding=1, bias=False), _gn(24), nn.SiLU(inplace=True), nn.Conv2d(24, 1, 1))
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
        dec = self.fpn(enc, f_s1, f_s2)
        direct_rgb_logits = self.rgb_head(dec['d1'])
        geom_out = self.geom3d_head(dec['p32'], dec['p4'], dec['d1'], direct_rgb_logits) if self.geom3d_head is not None else None
        rgb_logits = geom_out['roof_logits'] if geom_out is not None else direct_rgb_logits
        return {'hw': hw, 'norm_rgb': norm_rgb, 'dec': dec, 'rgb_logits': rgb_logits, 'direct_rgb_logits': direct_rgb_logits, 'geom_out': geom_out}

    def forward_full(self, rgb: torch.Tensor, prior: torch.Tensor, run_r2: bool = True, rgb_only_stage: bool = False) -> dict:
        cache = self.encode_rgb(rgb)
        hw = cache['hw']
        if rgb_only_stage:
            return {'rgb_logits': unpad_hw(cache['rgb_logits'], hw), 'direct_rgb_logits': unpad_hw(cache['direct_rgb_logits'], hw), 'geom_out': cache['geom_out']}

        pri_p, _ = pad_to_32(prior)
        dec = cache['dec']
        rgb_prob = torch.sigmoid(cache['rgb_logits'].float())

        raft_out = None
        working_pri = pri_p
        if self.raft_aligner is not None:
            policy = None
            if self.alignment_policy is not None:
                policy = lambda mask, flow, gate: self.alignment_policy(mask, flow, gate, rgb_prob, hw)
            raft_out = self.raft_aligner(cache['norm_rgb'], dec['p4'], dec['p8'], pri_p, alignment_policy=policy)
            working_pri = raft_out['aligned_prior']

        query_out = self.query_module(dec['p8'], dec['d2'], working_pri, rgb_prob) if self.query_module is not None else None

        feats = [dec['d1'], rgb_prob.to(dec['d1'].dtype), working_pri.to(dec['d1'].dtype), pri_p.to(dec['d1'].dtype)]
        if cache['geom_out'] is not None:
            feats.extend([cache['geom_out']['roof_from_3d_full'].to(dec['d1'].dtype), cache['geom_out']['facade_prob_full'].to(dec['d1'].dtype)])
        if query_out is not None:
            feats.extend([query_out['lock_map'].to(dec['d1'].dtype), query_out['exist_delta_map'].to(dec['d1'].dtype), query_out['blank_prob_map'].to(dec['d1'].dtype)])
        if raft_out is not None:
            feats.append(F.interpolate(raft_out['warp_gate_s4'], size=pri_p.shape[-2:], mode='bilinear', align_corners=False).to(dec['d1'].dtype))

        ref_out = self.refine_head(torch.cat(feats, dim=1)).float()
        delta = torch.tanh(ref_out[:, 0:1]) * 7.5
        gate = torch.sigmoid(ref_out[:, 1:2])
        blank_boost = F.softplus(ref_out[:, 2:3]).clamp(0.0, 8.0)
        if query_out is not None:
            gate = gate * query_out['lock_map']

        r1_logits = _prob_to_logit(working_pri) + gate * delta
        if query_out is not None:
            # 满幅空白注入（彻底修复旧版 -3.89 + 3.0 = -0.89 永远无法翻过 0.5 的死锁）
            far_blank = (1.0 - working_pri.float()).clamp(0.0, 1.0)
            r1_logits = r1_logits + far_blank * query_out['blank_prob_map'] * blank_boost + 1.5 * query_out['exist_delta_map']

        if run_r2:
            r1_prob = torch.sigmoid(r1_logits).detach()
            r2_in = torch.cat([dec['d1'], rgb_prob.to(dec['d1'].dtype), r1_prob.to(dec['d1'].dtype), working_pri.to(dec['d1'].dtype), (r1_prob - working_pri.float()).to(dec['d1'].dtype)], dim=1)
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
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward_full(rgb, prior, run_r2=True)
        return (
            torch.sigmoid(out['r1_logits'].float()),
            torch.sigmoid(out['final_logits'].float()),
            torch.sigmoid(out['rgb_logits'].float()),
            out['working_prior'].float(),
        )
