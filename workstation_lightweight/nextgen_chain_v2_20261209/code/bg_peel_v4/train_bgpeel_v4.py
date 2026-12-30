"""BgPeel-V4 完整三阶段闭环背景剥离原生多尺寸训练与三库审核脚本（严格 < 20.0M、零蒸馏、零教师）。

严格遵守项目永久锁定协议并根治 Light-V3 (Q1–Q4) 暴露的 6 项核心缺陷：
1. 原生多尺寸分桶训练与独立审核：BONAI 1024x1024 + Inria 1024x1024 + WHU 512x512，mild85 (~75.6% 输入)；
2. 开启三库真实逐实例 `return_shift_target=True`，端到端监督剥离特征 4D 刚性配准，严禁在真实 shift 图上强压流场归零；
3. 全部可选 batch 字段统一 `torch.as_tensor(...).to(device)`，兼容 numpy/tensor 两种 collate；
4. Warmup + 非反弹余弦退火（35 轮后锁定 0.05*lr，绝不回弹）；
5. 校准与审核同时报告 `direct(0.5)`、`calibrated(以对齐后 working_prior 为锚的 3 动作门控)` 与 `calibrated_on_initial(严格同 Q1-Q4 口径)`；
6. 训练轮次：下限 10 轮、早停耐心 5 轮、无紧上限 (`max_epochs=60`)，clean_min_calib=0.986。
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_CODE_ROOT), str(_CODE_ROOT / 'light_correction'), str(_CODE_ROOT / 'shared_eval')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models_bgpeel_v4 import BgPeelCompleteNet, _warp_with_pixel_flow
from visual_audit_zh import export_visual_audit_zh, stream_calibrate_3action, stream_eval_rules


def _to_dev(val, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if val is None:
        return None
    t = torch.as_tensor(val)
    if dtype is not None:
        t = t.to(dtype=dtype)
    return t.to(device, non_blocking=True)


def _sobel_grad_l1(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dy_p = prob[:, :, 1:, :] - prob[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_p = prob[:, :, :, 1:] - prob[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    vy = mask[:, :, 1:, :]
    vx = mask[:, :, :, 1:]
    return 0.5 * (
        ((dy_p - dy_t).abs() * vy).sum() / vy.sum().clamp_min(1.0)
        + ((dx_p - dx_t).abs() * vx).sum() / vx.sum().clamp_min(1.0)
    )


def _focal_tversky_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    prior: torch.Tensor | None = None,
    error_focus: float = 3.0,
    alpha: float = 0.35,
    beta: float = 0.65,
    gamma: float = 1.33,
) -> torch.Tensor:
    m = (valid > 0.5).float()
    t = target.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), t, reduction='none')
    if prior is not None and error_focus > 0.0:
        err = (prior.float() - t).abs()
        w = m * (1.0 + error_focus * err)
    else:
        w = m
    loss_bce = (bce * w).sum() / w.sum().clamp_min(1.0)

    p = torch.sigmoid(logits.float()) * m
    tm = t * m
    tp = (p * tm).sum(dim=(1, 2, 3))
    fp = (p * (1.0 - tm)).sum(dim=(1, 2, 3))
    fn = ((1.0 - p) * tm).sum(dim=(1, 2, 3))
    tversky = (tp + 1.0) / (tp + alpha * fp + beta * fn + 1.0)
    loss_ft = torch.pow((1.0 - tversky).clamp_min(1e-6), gamma).mean()
    loss_grad = _sobel_grad_l1(torch.sigmoid(logits.float()), t, m)
    return loss_bce + loss_ft + 1.5 * loss_grad


def apply_3action_rule(
    anchor_prior: torch.Tensor,
    prob: torch.Tensor,
    add_blank_th: float,
    add_edge_th: float,
    erase_th: float,
) -> torch.Tensor:
    """3 动作分通道门控（支持以对齐后 working_prior 或原始 initial 为锚）。"""
    is_fg = anchor_prior >= 0.5
    near_fg = (F.max_pool2d(is_fg.float(), kernel_size=17, stride=1, padding=8) >= 0.5) & (~is_fg)
    far_bg = (~is_fg) & (~near_fg)
    keep_fg = is_fg & (prob >= erase_th)
    add_edge = near_fg & (prob >= add_edge_th)
    add_blank = far_bg & (prob >= add_blank_th)
    return (keep_fg | add_edge | add_blank).float()


def _maybe_augment_clean_whole_shift(
    ini: torch.Tensor,
    ref: torch.Tensor,
    val: torch.Tensor,
    shift_target_s4: torch.Tensor,
    shift_active_s4: torch.Tensor,
    shift_weight_s4: torch.Tensor,
    prob: float = 0.18,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """仅在部分 clean 样本上注入全图刚性平移并同步写入 shift_target_s4，补充全图系统性偏移监督且绝不覆盖真实 shift 标签！"""
    b, _, h, w = ini.shape
    ini_o = ini.clone()
    st_o = shift_target_s4.clone()
    sa_o = shift_active_s4.clone()
    sw_o = shift_weight_s4.clone()
    sh, sw = st_o.shape[-2:]
    for bi in range(b):
        err_r = float(((ini[bi] - ref[bi]).abs() * (val[bi] > 0.5).float()).sum().item()) / float(
            max(1.0, (ref[bi] * (val[bi] > 0.5).float()).sum().item())
        )
        if err_r < 0.005 and float(torch.rand(1).item()) < prob:
            dx = float(torch.randint(4, 21, (1,)).item()) * (1.0 if float(torch.rand(1).item()) < 0.5 else -1.0)
            dy = float(torch.randint(4, 21, (1,)).item()) * (1.0 if float(torch.rand(1).item()) < 0.5 else -1.0)
            fl_neg = torch.tensor([-dx, -dy], device=ini.device, dtype=torch.float32).view(1, 2, 1, 1).expand(1, 2, h, w)
            warped = (_warp_with_pixel_flow(ref[bi : bi + 1], fl_neg) >= 0.5).float() * (val[bi : bi + 1] > 0.5).float()
            ini_o[bi : bi + 1] = warped
            both_s4 = ((F.avg_pool2d(torch.maximum(ref[bi : bi + 1], warped), 4, 4) > 0.05).float())[0, 0]
            if both_s4.shape != (sh, sw):
                both_s4 = F.interpolate(both_s4[None, None], size=(sh, sw), mode='nearest')[0, 0]
            bm = both_s4 > 0.5
            st_o[bi, 0, bm] = dx
            st_o[bi, 1, bm] = dy
            sa_o[bi, 0, bm] = 1.0
            sw_o[bi, 0, bm] = 1.0
    return ini_o, st_o, sa_o, sw_o


def compute_bgpeel_v4_loss(
    out: dict,
    prior: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    shift_target_s4: torch.Tensor | None = None,
    shift_active_s4: torch.Tensor | None = None,
    shift_weight_s4: torch.Tensor | None = None,
    phys_offset_s4: torch.Tensor | None = None,
    phys_facade_s4: torch.Tensor | None = None,
    has_phys: torch.Tensor | None = None,
    rgb_only_stage: bool = False,
) -> torch.Tensor:
    m = (valid > 0.5).float()
    t = target.float()
    H, W = t.shape[-2:]
    peel = out['peel_out']

    # 1. 主纯 RGB 高分屋顶损失
    loss_rgb = _focal_tversky_bce_loss(out['rgb_logits'], t, valid, prior=None, error_focus=0.0)

    # 2. 两层 s2 高分背景剥离损失（Layer 1 高召回 + Layer 2 在线 5x 硬负例挖掘 + 边界梯度）
    e_log = peel['easy_logits_s2'][..., : (H + 1) // 2, : (W + 1) // 2].float()
    h_log = peel['hard_logits_s2'][..., : (H + 1) // 2, : (W + 1) // 2].float()
    h2, w2 = e_log.shape[-2:]
    t_s2 = (F.interpolate(t, size=(h2, w2), mode='area') >= 0.45).float()
    m_s2 = (F.interpolate(m, size=(h2, w2), mode='nearest') > 0.5).float()

    # Layer 1: 高召回易背景剥离
    w_l1 = (1.0 + 1.0 * t_s2) * m_s2
    l1_bce = (F.binary_cross_entropy_with_logits(e_log, t_s2, reduction='none') * w_l1).sum() / w_l1.sum().clamp_min(1.0)
    p1_s2 = torch.sigmoid(e_log)
    l1_inter = (p1_s2 * t_s2 * m_s2).flatten(1).sum(1)
    l1_union = ((p1_s2 + t_s2) * m_s2).flatten(1).sum(1)
    l1_dice = (1.0 - (2.0 * l1_inter + 1e-5) / (l1_union + 1e-5)).mean()

    # Layer 2: 在线挖掘硬负例 (通过 Layer 1 却是背景的侧立面/阴影/操场)，施加 5x 重权 + 边界锐化
    hard_neg_s2 = (1.0 - t_s2) * (p1_s2.detach() > 0.20).float() * m_s2
    w_l2 = (1.0 + 1.0 * t_s2 + 4.0 * hard_neg_s2) * m_s2
    l2_bce = (F.binary_cross_entropy_with_logits(h_log, t_s2, reduction='none') * w_l2).sum() / w_l2.sum().clamp_min(1.0)
    p2_s2 = torch.sigmoid(h_log)
    l2_inter = (p2_s2 * t_s2 * m_s2).flatten(1).sum(1)
    l2_union = ((p2_s2 + t_s2) * m_s2).flatten(1).sum(1)
    l2_dice = (1.0 - (2.0 * l2_inter + 1e-5) / (l2_union + 1e-5)).mean()
    l2_grad = _sobel_grad_l1(p2_s2, t_s2, m_s2)
    loss_peel = 0.35 * (l1_bce + 0.5 * l1_dice) + 0.65 * (l2_bce + 0.5 * l2_dice + 0.8 * l2_grad)

    # 3. 特征空间正交解耦损失（零额外标注：拉远真屋顶原型与硬负例立面/阴影原型）
    roof_s4 = peel['roof_s4'].float()
    h4, w4 = roof_s4.shape[-2:]
    t_s4 = (F.interpolate(t, size=(h4, w4), mode='area') >= 0.45).float()
    m_s4 = (F.interpolate(m, size=(h4, w4), mode='nearest') > 0.5).float()
    p1_s4 = F.interpolate(p1_s2.detach(), size=(h4, w4), mode='area')
    hn_s4 = (1.0 - t_s4) * (p1_s4 > 0.20).float() * m_s4
    fg_s4 = t_s4 * m_s4
    has_both = (fg_s4.flatten(1).sum(1) >= 4.0) & (hn_s4.flatten(1).sum(1) >= 4.0)
    if bool(has_both.any().item()):
        mu_fg = (roof_s4 * fg_s4).sum(dim=(2, 3)) / fg_s4.sum(dim=(2, 3)).clamp_min(1.0)
        mu_hn = (roof_s4 * hn_s4).sum(dim=(2, 3)) / hn_s4.sum(dim=(2, 3)).clamp_min(1.0)
        cos_fh = (F.normalize(mu_fg[has_both], dim=1, eps=1e-6) * F.normalize(mu_hn[has_both], dim=1, eps=1e-6)).sum(dim=1)
        loss_ortho = F.relu(cos_fh - 0.05).pow(2).mean()
    else:
        loss_ortho = roof_s4.sum() * 0.0

    # 4. 公开 3D 几何一致性损失（零教师）
    loss_geom = roof_s4.new_zeros(())
    g = peel.get('geom_out')
    if g is not None:
        r3d = g['roof_from_3d_s4'].float().clamp(1e-4, 1.0 - 1e-4)
        loss_geom = loss_geom + 0.35 * ((F.binary_cross_entropy(r3d, t_s4, reduction='none') * m_s4).sum() / m_s4.sum().clamp_min(1.0))
        if phys_offset_s4 is not None and has_phys is not None and bool((has_phys > 0.5).any().item()):
            hp = (has_phys.view(-1, 1, 1, 1) > 0.5).float()
            off_gt = F.interpolate(phys_offset_s4.float(), size=(h4, w4), mode='bilinear', align_corners=False)
            m_p = m_s4 * hp
            fg_p = t_s4 * m_p
            off_l1 = F.smooth_l1_loss(g['offset_s4'].float(), off_gt, reduction='none').mean(dim=1, keepdim=True)
            loss_geom = loss_geom + 0.20 * ((off_l1 * fg_p).sum() / fg_p.sum().clamp_min(1.0))
            mean_off = (off_gt * fg_p).sum(dim=(2, 3)) / fg_p.sum(dim=(2, 3)).clamp_min(1.0)
            valid_tilt = (mean_off.norm(dim=1) > 1.0) & (has_phys.view(-1) > 0.5)
            if bool(valid_tilt.any().item()):
                cos_t = (g['scene_tilt'][valid_tilt] * F.normalize(mean_off[valid_tilt], dim=1, eps=1e-6)).sum(dim=1)
                loss_geom = loss_geom + 0.20 * (1.0 - cos_t).mean()
            if phys_facade_s4 is not None:
                fac_gt = (F.interpolate(phys_facade_s4.float(), size=(h4, w4), mode='nearest') >= 0.5).float()
                fac_bce = F.binary_cross_entropy_with_logits(g['facade_logits_s4'].float(), fac_gt, reduction='none')
                loss_geom = loss_geom + 0.35 * ((fac_bce * m_p).sum() / m_p.sum().clamp_min(1.0))
            fp_gt_s4 = (_warp_with_pixel_flow(t_s4, -off_gt / 4.0) >= 0.5).float()
            fp_bce = F.binary_cross_entropy_with_logits(g['footprint_logits_s4'].float(), fp_gt_s4, reduction='none')
            loss_geom = loss_geom + 0.30 * ((fp_bce * m_p).sum() / m_p.sum().clamp_min(1.0))

    if rgb_only_stage:
        return loss_rgb + 0.85 * loss_peel + 0.20 * loss_ortho + loss_geom

    # 5. 主纠错损失（R1 + R2）与 Clean 零编辑约束
    loss_r1 = _focal_tversky_bce_loss(out['r1_logits'], t, valid, prior=prior, error_focus=3.0)
    loss_r2 = _focal_tversky_bce_loss(out['final_logits'], t, valid, prior=prior, error_focus=3.5)

    err_sum = ((prior.float() - t).abs() * m).sum(dim=(1, 2, 3))
    fg_sum = (t * m).sum(dim=(1, 2, 3)).clamp_min(1.0)
    is_clean = (err_sum / fg_sum < 0.005).float().view(-1, 1, 1, 1)
    clean_mask = is_clean * m
    p_r1 = torch.sigmoid(out['r1_logits'].float())
    p_r2 = torch.sigmoid(out['final_logits'].float())
    if float(clean_mask.sum().item()) > 1.0:
        loss_clean = (
            ((p_r1 - prior.float()).abs() * clean_mask).sum() / clean_mask.sum()
            + ((p_r2 - prior.float()).abs() * clean_mask).sum() / clean_mask.sum()
        )
    else:
        loss_clean = prior.new_zeros(())

    # 6. 真实逐实例 + 全图 4D 刚性配准损失（彻底修复 Q1/Q4 在真 shift 样本上误压流场归零的 Bug！）
    loss_raft = prior.new_zeros(())
    ro = out.get('raft_out')
    if ro is not None:
        ap = ro['aligned_prior'][..., :H, :W].float().clamp(1e-4, 1.0 - 1e-4)
        loss_raft = loss_raft + 0.45 * ((F.binary_cross_entropy(ap, t, reduction='none') * m).sum() / m.sum().clamp_min(1.0))
        if shift_target_s4 is not None and shift_active_s4 is not None and shift_weight_s4 is not None:
            st = F.interpolate(shift_target_s4.float(), size=(h4, w4), mode='nearest')
            sa = (F.interpolate(shift_active_s4.float(), size=(h4, w4), mode='nearest') > 0.5).float()
            sw = F.interpolate(shift_weight_s4.float(), size=(h4, w4), mode='nearest')
            # 逐像素 4 步 ConvGRU 迭代流场监督（仅监督 shift_active 与未移位建筑，绝不污染空白区或错杀真 shift！）
            sup_mask = ((sa > 0.5) | (sw > 0.1)).float() * m_s4
            if float(sup_mask.sum().item()) > 1.0:
                w_flow = (1.0 + 3.0 * sa) * sup_mask
                for step_i, fl_i in enumerate(ro['flow_iters_s4']):
                    w_i = 0.8 ** (len(ro['flow_iters_s4']) - 1 - step_i)
                    l_fl = F.smooth_l1_loss(fl_i.float(), st, reduction='none', beta=1.5).mean(dim=1, keepdim=True)
                    loss_raft = loss_raft + 0.08 * w_i * ((l_fl * w_flow).sum() / w_flow.sum().clamp_min(1.0))
                l_eff = F.smooth_l1_loss(ro['flow_s4_px'].float(), st, reduction='none', beta=1.5).mean(dim=1, keepdim=True)
                loss_raft = loss_raft + 0.12 * ((l_eff * w_flow).sum() / w_flow.sum().clamp_min(1.0))
                # 监督局部门控 warp_gate_s4：真平移区→1，未平移建筑→0
                wg_bce = F.binary_cross_entropy(ro['warp_gate_s4'].float().clamp(1e-4, 1.0 - 1e-4), sa, reduction='none')
                loss_raft = loss_raft + 0.30 * ((wg_bce * sup_mask).sum() / sup_mask.sum().clamp_min(1.0))

            # 整图系统性公共平移监督（自动判断本图是否为全图共性偏移）
            bsz = st.shape[0]
            tgt_g_xy = st.new_zeros((bsz, 2))
            tgt_g_gate = st.new_zeros((bsz, 1))
            for bi in range(bsz):
                am = sa[bi, 0] > 0.5
                fm = sw[bi, 0] > 0.1
                if int(am.sum().item()) >= 8 and int(fm.sum().item()) >= 8:
                    dx_v = st[bi, 0, am]
                    dy_v = st[bi, 1, am]
                    std_xy = float((dx_v.std() + dy_v.std()).item()) if dx_v.numel() > 1 else 0.0
                    frac = float(am.sum().item()) / float(fm.sum().item())
                    if std_xy < 2.2 and frac >= 0.20:
                        tgt_g_xy[bi, 0] = dx_v.mean()
                        tgt_g_xy[bi, 1] = dy_v.mean()
                        tgt_g_gate[bi, 0] = 1.0
            loss_raft = loss_raft + 0.30 * F.binary_cross_entropy(ro['global_gate'].float().clamp(1e-4, 1.0 - 1e-4), tgt_g_gate)
            has_g = tgt_g_gate[:, 0] > 0.5
            if bool(has_g.any().item()):
                loss_raft = loss_raft + 0.10 * F.smooth_l1_loss(ro['global_shift_px'][has_g], tgt_g_xy[has_g], beta=1.5)
        # 仅在真正 clean 图上强压流场归零，绝不误杀真实 shift 图！
        clean_s4 = is_clean * m_s4
        if float(clean_s4.sum().item()) > 1.0:
            loss_raft = loss_raft + 0.06 * ((ro['flow_s4_px'].float().abs().mean(dim=1, keepdim=True) * clean_s4).sum() / clean_s4.sum())

    # 7. Stage-3 场景目标库纯度剥离 + 分歧感知完好锁监督
    loss_bank = prior.new_zeros(())
    bo = out.get('bank_out')
    if bo is not None:
        wp_s4 = F.interpolate(out['working_prior'].detach().float(), size=(h4, w4), mode='area')
        blank_s4 = ((wp_s4 < 0.35).float()) * m_s4
        blank_gt = ((t_s4 > 0.5) & (wp_s4 < 0.35)).float()
        if float(blank_s4.sum().item()) > 1.0:
            w_bp = blank_s4 * (1.0 + 4.0 * blank_gt + 3.0 * is_clean * (1.0 - blank_gt))
            bp_bce = F.binary_cross_entropy_with_logits(bo['blank_purity_logits_s4'].float(), blank_gt, reduction='none')
            loss_bank = loss_bank + 0.45 * ((bp_bce * w_bp).sum() / w_bp.sum().clamp_min(1.0))

        # 监督分歧感知编辑许可图：真正存在错标的局部膨胀带→1，完好建筑内部→0
        raw_err_s4 = ((wp_s4 - t_s4).abs() > 0.25).float()
        err_gt_s4 = (F.max_pool2d(raw_err_s4, kernel_size=3, stride=1, padding=1) > 0.5).float()
        w_eg = m_s4 * (1.0 + 1.5 * is_clean + 1.5 * err_gt_s4)
        eg_bce = F.binary_cross_entropy_with_logits(bo['error_gate_logits_s4'].float(), err_gt_s4, reduction='none')
        loss_bank = loss_bank + 0.35 * ((eg_bce * w_eg).sum() / w_eg.sum().clamp_min(1.0))

    return (
        1.0 * loss_r2
        + 0.5 * loss_r1
        + 0.8 * loss_rgb
        + 0.70 * loss_peel
        + 0.15 * loss_ortho
        + 0.85 * loss_geom
        + 2.5 * loss_clean
        + loss_raft
        + loss_bank
    )


@torch.no_grad()
def _collect_probs(model: BgPeelCompleteNet, loader, device: torch.device) -> list[dict]:
    model.eval()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    cached = []
    for batch in loader:
        rgb = torch.as_tensor(batch['rgb'], device=device, dtype=torch.float32)
        ini = torch.as_tensor(batch['initial'], device=device, dtype=torch.float32)
        ref = torch.as_tensor(batch['reference'], dtype=torch.float32)
        val = torch.as_tensor(batch['valid'], dtype=torch.float32)
        modes = list(batch['mode'])
        with amp:
            p_r1, p_fin, p_rgb, w_pri = model.predict_prob(rgb, ini)
        cached.append(
            {
                'r1': p_r1.detach().cpu().to(torch.float16),
                'fin': p_fin.detach().cpu().to(torch.float16),
                'rgb': p_rgb.detach().cpu().to(torch.float16),
                'wpri': w_pri.detach().cpu().to(torch.float16),
                'initial': ini.cpu().to(torch.float16),
                'reference': ref.to(torch.uint8),
                'valid': val.to(torch.uint8),
                'mode': modes,
            }
        )
    return cached


def _score_cached(cached: list[dict], rule: dict[str, float], anchor: str = 'working_prior') -> dict:
    from train_lite import _add_counts, _empty_counts, _summarize_totals, counts

    totals: dict[str, list[dict[str, int]]] = {}
    rgb_totals = _empty_counts()
    for item in cached:
        ini = item['initial'].float()
        anc = item['wpri'].float() if anchor == 'working_prior' else ini
        r1 = apply_3action_rule(anc, item['r1'].float(), rule['add_blank_th'], rule['add_edge_th'], rule['erase_th'])
        fin = apply_3action_rule(anc, item['fin'].float(), rule['add_blank_th'], rule['add_edge_th'], rule['erase_th'])
        rgb_m = (item['rgb'].float() >= 0.5).numpy()
        ref = (item['reference'].float() >= 0.5).numpy()
        val = (item['valid'].float() > 0.5).numpy()
        ini_np = (ini >= 0.5).numpy()
        r1_np = (r1 >= 0.5).numpy()
        fin_np = (fin >= 0.5).numpy()
        for i, mode in enumerate(item['mode']):
            _add_counts(rgb_totals, counts(ini_np[i, 0], rgb_m[i, 0], ref[i, 0], val[i, 0]))
            slot = totals.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
            _add_counts(slot[0], counts(ini_np[i, 0], ini_np[i, 0], ref[i, 0], val[i, 0]))
            _add_counts(slot[1], counts(ini_np[i, 0], r1_np[i, 0], ref[i, 0], val[i, 0]))
            _add_counts(slot[2], counts(ini_np[i, 0], fin_np[i, 0], ref[i, 0], val[i, 0]))
    return _summarize_totals(totals, rgb_totals)


def _calibrate_3action(cached_calib: list[dict], clean_min: float = 0.986, anchor: str = 'working_prior') -> tuple[dict[str, float], dict, bool]:
    base_rule = {'add_blank_th': 0.50, 'add_edge_th': 0.50, 'erase_th': 0.50}
    best_rule = dict(base_rule)
    best_res = _score_cached(cached_calib, base_rule, anchor=anchor)
    best_pass = best_res['clean_iou'] >= clean_min
    best_key = (1 if best_pass else 0, best_res['final_corrupted_macro_iou'], best_res['clean_iou'])

    for ab in (0.50, 0.60, 0.70, 0.80, 0.88, 0.94):
        for ae in (0.45, 0.55, 0.65, 0.75):
            for er in (0.50, 0.40, 0.30, 0.20):
                rule = {'add_blank_th': ab, 'add_edge_th': ae, 'erase_th': er}
                res = _score_cached(cached_calib, rule, anchor=anchor)
                ok = res['clean_iou'] >= clean_min
                key = (1 if ok else 0, res['final_corrupted_macro_iou'], res['clean_iou'])
                if key > best_key:
                    best_key = key
                    best_rule = rule
                    best_res = res
                    best_pass = ok
    return best_rule, best_res, best_pass


@torch.no_grad()
def _benchmark_latency_1024(model: BgPeelCompleteNet, device: torch.device, warmup: int = 8, iters: int = 20) -> dict:
    model.eval()
    rgb = torch.rand((1, 3, 1024, 1024), device=device)
    pri = torch.zeros((1, 1, 1024, 1024), device=device)
    pri[:, :, 200:320, 200:340] = 1.0
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        with amp:
            _ = model.predict_prob(rgb, pri)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        with amp:
            _ = model.predict_prob(rgb, pri)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        ts.append((time.perf_counter() - t0) * 1000.0)
    vram = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == 'cuda' else 0.0
    return {
        'resolution': '1024x1024',
        'median_ms': round(float(np.median(ts)), 2),
        'mean_ms': round(float(np.mean(ts)), 2),
        'peak_vram_mib': round(float(vram), 1),
    }


def _build_native_multisize_loaders(
    cache_dir: str,
    multi_manifest: dict,
    excluded_groups: list[str],
    epoch: int,
    phys3d_dir: str | None,
    bs_1024: int,
    bs_512: int,
    workers: int,
    functional_test: bool,
) -> list[tuple[str, torch.utils.data.DataLoader]]:
    """三库原生多尺寸分桶加载器（全部开启真实 return_shift_target=True）。"""
    from train_branches import Phys3DAndTeacherBONAIDataset, _collate_branch
    from train_lite import ImageMaskRoofEpisodes, PROJECT_ROOT, _make_loader, corrupt_severe_fn

    sz_big = 256 if functional_test else 1024
    sz_whu = 256 if functional_test else 512

    bonai_settings = {
        'patch_size': sz_big,
        'train_crops_per_image': 1,
        'seed': 20261202,
        'validation_seed': 20261202 + 777,
    }
    bonai_ds = Phys3DAndTeacherBONAIDataset(
        cache=cache_dir,
        project_root=PROJECT_ROOT,
        settings=bonai_settings,
        excluded_groups=excluded_groups,
        phys3d_dir=phys3d_dir,
        teacher_dir=None,
        clean_every=4,
        epoch=epoch,
        functional_test=functional_test,
        return_center_target=False,
        return_instances=False,
        return_shift_target=True,
    )
    bonai_loader = torch.utils.data.DataLoader(
        bonai_ds,
        batch_size=1 if functional_test else bs_1024,
        shuffle=True,
        num_workers=0 if functional_test else workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate_branch,
        drop_last=not functional_test,
    )
    loaders = [('bonai_1024', bonai_loader)]

    if multi_manifest.get('whu_train'):
        whu_ds = ImageMaskRoofEpisodes(
            items=multi_manifest['whu_train'],
            corrupt_severe_fn=corrupt_severe_fn,
            seed=20261202 + 101,
            epoch=epoch,
            training=True,
            severity='mild85',
            clean_ratio=0.25,
            mild_ratio=0.75,
            return_center_target=False,
            return_shift_target=True,
            patch_size=sz_whu,
            max_samples_per_epoch=2 if functional_test else 1600,
        )
        loaders.append(('whu_512', _make_loader(whu_ds, 1 if functional_test else bs_512, 0 if functional_test else workers, shuffle=True)))

    if multi_manifest.get('inria_train'):
        inria_ds = ImageMaskRoofEpisodes(
            items=multi_manifest['inria_train'],
            corrupt_severe_fn=corrupt_severe_fn,
            seed=20261202 + 202,
            epoch=epoch,
            training=True,
            severity='mild85',
            clean_ratio=0.25,
            mild_ratio=0.75,
            return_center_target=False,
            return_shift_target=True,
            patch_size=sz_big,
            max_samples_per_epoch=2 if functional_test else 800,
        )
        loaders.append(('inria_1024', _make_loader(inria_ds, 1 if functional_test else bs_1024, 0 if functional_test else workers, shuffle=True)))
    return loaders


def _make_warmup_cosine_scheduler(optimizer, warmup_steps: int, decay_steps: int, min_factor: float = 0.05):
    """线性预热 + 余弦退火并在末段锁定 min_factor（彻底消除 30 轮后余弦反弹 Bug）。"""
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(0.1, float(step + 1) / float(warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, decay_steps))
        if prog >= 1.0:
            return min_factor
        return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    parser = argparse.ArgumentParser(description='BgPeel-V4 (<20M) Complete Tri-Stage Closed-Loop Background Peeling Trainer')
    parser.add_argument('--variant', choices=['bgpeel_complete', 'bgpeel_solo', 'pure_bgpeel_solo'], default='bgpeel_complete')
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--multi-data-manifest', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pretrained-file', default=None)
    parser.add_argument('--vendor-dir', default=None)
    parser.add_argument('--phys3d-dir', default=None)
    parser.add_argument('--bs-1024', type=int, default=2)
    parser.add_argument('--bs-512', type=int, default=8)
    parser.add_argument('--eff-batch', type=int, default=16)
    parser.add_argument('--eval-batch-1024', type=int, default=2)
    parser.add_argument('--eval-batch-512', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1.5e-4)
    parser.add_argument('--stage0-rgb-epochs', type=int, default=6)
    parser.add_argument('--max-epochs', type=int, default=60)
    parser.add_argument('--min-epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--clean-min-calib', type=float, default=0.986)
    parser.add_argument('--functional-test', action='store_true')
    args = parser.parse_args()

    from train_lite import (
        ImageMaskRoofEpisodes,
        _build_bonai_val_loader,
        _make_loader,
        configure_runtime,
        corrupt_severe_fn,
        materialize_batch,
        prepare_partition,
        write_json,
    )

    work_root = configure_runtime(args.work_root)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(20261209)
    np.random.seed(20261209)
    random.seed(20261209)

    excluded_groups = ['L18_107040_219552']
    part_settings = {
        'patch_size': 256 if args.functional_test else 1024,
        'batch_per_gpu': 1 if args.functional_test else args.eval_batch_1024,
        'workers_per_gpu': 0,
        'precision': 'bfloat16',
        'train_crops_per_image': 1,
        'validation_crops_per_image': 1,
        'seed': 20261202,
        'validation_seed': 20261202 + 777,
        'calibration_fraction': 0.5,
        'calibration_seed': 20261104,
        'release_current_below': 0.5,
        'release_candidate_threshold': 0.85,
    }
    _, partition = prepare_partition(args.cache, part_settings, functional_only=args.functional_test, verify=False)
    multi_manifest = json.loads(Path(args.multi_data_manifest).read_text(encoding='utf-8'))

    run_dir = work_root / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model = BgPeelCompleteNet(
        variant=args.variant,
        pretrained_file=args.pretrained_file,
        vendor_dir=args.vendor_dir,
    ).to(device)
    total_params = model.count_infer_params()
    assert total_params < 20_000_000, f'Hard <20M budget violated: {total_params}'
    print(f'>>> [{args.run_name}] variant={args.variant} params={total_params/1e6:.2f}M (<20M OK) device={device}', flush=True)

    calib_1024 = _build_bonai_val_loader(args.cache, part_settings, partition['calibration_groups'], excluded_groups, 'mild85')
    audit_1024 = _build_bonai_val_loader(args.cache, part_settings, partition['audit_groups'], excluded_groups, 'mild85')
    if args.functional_test:
        calib_1024.dataset.indices = calib_1024.dataset.indices[:5]
        audit_1024.dataset.indices = audit_1024.dataset.indices[:5]

    calib_val_fast = _build_bonai_val_loader(args.cache, part_settings, partition['calibration_groups'], excluded_groups, 'mild85')
    if args.functional_test:
        calib_val_fast.dataset.indices = calib_val_fast.dataset.indices[:5]
    else:
        n_im = len(calib_val_fast.dataset.indices) // 5
        picked = []
        for ii in range(0, n_im, 3):
            picked.extend(calib_val_fast.dataset.indices[ii * 5 : ii * 5 + 5])
        calib_val_fast.dataset.indices = picked

    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    hist_path = run_dir / 'history.jsonl'
    best_path = run_dir / 'best.pt'

    def _run_mixed_epoch(epoch_idx: int, optimizer, scheduler, rgb_only_stage: bool) -> float:
        loaders = _build_native_multisize_loaders(
            cache_dir=args.cache,
            multi_manifest=multi_manifest,
            excluded_groups=excluded_groups,
            epoch=epoch_idx,
            phys3d_dir=args.phys3d_dir if model.use_geom3d else None,
            bs_1024=args.bs_1024,
            bs_512=args.bs_512,
            workers=2,
            functional_test=args.functional_test,
        )
        iters = {name: iter(ld) for name, ld in loaders}
        schedule = []
        for name, ld in loaders:
            schedule.extend([name] * len(ld))
        rng = random.Random(20261209 + epoch_idx * 31)
        rng.shuffle(schedule)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        acc_samples = 0
        eff_b = 1 if args.functional_test else args.eff_batch
        loss_sum = 0.0
        n_batches = 0

        for idx, name in enumerate(schedule, start=1):
            batch = materialize_batch(next(iters[name]), pin_memory=(device.type == 'cuda'))
            rgb = _to_dev(batch['rgb'], device, torch.float32)
            ini = _to_dev(batch['initial'], device, torch.float32)
            ref = _to_dev(batch['reference'], device, torch.float32)
            val = _to_dev(batch['valid'], device, torch.float32)
            phys_off = _to_dev(batch.get('offset_s4'), device, torch.float32)
            phys_fac = _to_dev(batch.get('facade_s4'), device, torch.float32)
            has_phys = _to_dev(batch.get('has_phys'), device, torch.float32)
            st_s4 = _to_dev(batch.get('shift_target_s4'), device, torch.float32)
            sa_s4 = _to_dev(batch.get('shift_active_s4'), device, torch.float32)
            sw_s4 = _to_dev(batch.get('shift_weight_s4'), device, torch.float32)

            if model.use_raft and (not rgb_only_stage) and (st_s4 is not None) and (sa_s4 is not None) and (sw_s4 is not None):
                ini, st_s4, sa_s4, sw_s4 = _maybe_augment_clean_whole_shift(ini, ref, val, st_s4, sa_s4, sw_s4, prob=0.18)

            bsz = int(rgb.shape[0])
            with amp_ctx:
                out = model.forward_full(rgb, ini, run_r2=not rgb_only_stage, rgb_only_stage=rgb_only_stage)
            loss = compute_bgpeel_v4_loss(
                out=out,
                prior=ini,
                target=ref,
                valid=val,
                shift_target_s4=st_s4,
                shift_active_s4=sa_s4,
                shift_weight_s4=sw_s4,
                phys_offset_s4=phys_off,
                phys_facade_s4=phys_fac,
                has_phys=has_phys,
                rgb_only_stage=rgb_only_stage,
            )
            (loss * (float(bsz) / float(eff_b))).backward()
            loss_sum += float(loss.detach().item())
            n_batches += 1
            acc_samples += bsz
            if acc_samples >= eff_b or idx == len(schedule):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                acc_samples = 0
        return loss_sum / max(1, n_batches)

    # Stage-0: 原生多尺寸两层软背景剥离 + 3D 几何 + 正交特征独立预热
    s0_ep = (1 if args.functional_test else args.stage0_rgb_epochs) if args.stage0_rgb_epochs > 0 else 0
    if s0_ep > 0:
        opt0 = torch.optim.AdamW(model.parameters(), lr=args.lr * 1.2, weight_decay=0.01)
        est_s0 = 2 if args.functional_test else max(1, (2412 + 800 + 1600) // args.eff_batch)
        sch0 = _make_warmup_cosine_scheduler(opt0, warmup_steps=max(1, est_s0 // 2), decay_steps=max(1, s0_ep * est_s0), min_factor=0.25)
        for ep in range(1, s0_ep + 1):
            t0 = time.time()
            l0 = _run_mixed_epoch(ep - 1, opt0, sch0, rgb_only_stage=True)
            print(f'[{args.run_name} stage0_peel_rgb {ep}/{s0_ep}] loss={l0:.4f} ({time.time()-t0:.1f}s)', flush=True)

    # 主联合训练阶段（下限 10 轮、早停耐心 5 轮、无紧上限）
    max_ep = 2 if args.functional_test else args.max_epochs
    min_ep = 1 if args.functional_test else args.min_epochs
    patience = args.patience
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    est_steps_per_ep = 2 if args.functional_test else max(1, (2412 + 800 + 1600) // args.eff_batch)
    scheduler = _make_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=max(1, est_steps_per_ep),
        decay_steps=max(1, 35 * est_steps_per_ep),
        min_factor=0.05,
    )

    best_score = -1.0
    best_ep = 0
    no_improve = 0
    raw_rule = {'add_blank_th': 0.50, 'add_edge_th': 0.50, 'erase_th': 0.50}

    for epoch in range(1, max_ep + 1):
        t0 = time.time()
        avg_loss = _run_mixed_epoch(s0_ep + epoch - 1, optimizer, scheduler, rgb_only_stage=False)
        vm = stream_eval_rules(model, calib_val_fast, device, {'raw': (raw_rule, 'working_prior')})['raw']
        cor_v = vm['final_corrupted_macro_iou']
        cln_v = vm['clean_iou']
        rgb_v = vm['rgb_only_iou']
        score = 0.75 * cor_v + 0.25 * cln_v
        if cln_v < 0.975:
            score -= (0.975 - cln_v) * 0.5
        dt = time.time() - t0
        rec = {
            'epoch': epoch,
            'loss': round(avg_loss, 5),
            'val1024_cor_iou': round(cor_v, 6),
            'val1024_clean_iou': round(cln_v, 6),
            'val1024_rgb_iou': round(rgb_v, 6),
            'score': round(score, 6),
            'seconds': round(dt, 1),
        }
        with hist_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print(
            f'[{args.run_name} ep {epoch}/{max_ep}] loss={avg_loss:.4f} '
            f'val1024_cor={cor_v*100:.2f}% clean={cln_v*100:.2f}% rgb={rgb_v*100:.2f}% score={score:.4f} ({dt:.1f}s)',
            flush=True,
        )
        if score > best_score + 1e-4:
            best_score = score
            best_ep = epoch
            no_improve = 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'score': score}, best_path)
        else:
            no_improve += 1
            if epoch >= min_ep and no_improve >= patience:
                print(f'>>> [{args.run_name}] Early stopped at ep {epoch} (best ep={best_ep}, score={best_score:.4f})', flush=True)
                break

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=False)['model'], strict=True)

    # 零内存流式 1ms 位精确校准 + 三库原生独立审核 + 自动导出中文诊错与三层剥离热力图集
    best_rule, clean_pass = stream_calibrate_3action(model, calib_1024, device, clean_min=args.clean_min_calib, anchor='working_prior')
    best_rule_ini, clean_pass_ini = stream_calibrate_3action(model, calib_1024, device, clean_min=args.clean_min_calib, anchor='initial')
    rule_specs = {
        'direct': (raw_rule, 'working_prior'),
        'calibrated': (best_rule, 'working_prior'),
        'calibrated_on_initial': (best_rule_ini, 'initial'),
    }
    calib_res = stream_eval_rules(model, calib_1024, device, rule_specs)
    calib_raw, calib_cal, calib_cal_ini = calib_res['direct'], calib_res['calibrated'], calib_res['calibrated_on_initial']
    audit_res = stream_eval_rules(model, audit_1024, device, rule_specs)
    audit_raw, audit_cal, audit_cal_ini = audit_res['direct'], audit_res['calibrated'], audit_res['calibrated_on_initial']

    ext_reports = {}
    ext_vis_specs = []
    for ds_key, manifest_key, seed_off, bs in (
        ('whu_512', 'whu_val', 301, 1 if args.functional_test else args.eval_batch_512),
        ('inria_1024', 'inria_val', 401, 1 if args.functional_test else args.eval_batch_1024),
    ):
        items = (multi_manifest.get(manifest_key) or [])[:2] if args.functional_test else (multi_manifest.get(manifest_key) or [])
        if not items:
            continue
        ds = ImageMaskRoofEpisodes(
            items=items,
            corrupt_severe_fn=corrupt_severe_fn,
            seed=20261202 + seed_off,
            training=False,
            severity='mild85',
            include_clean=True,
        )
        ld = _make_loader(ds, batch_size=bs, workers=0, shuffle=False)
        eres = stream_eval_rules(model, ld, device, rule_specs)
        ext_reports[f'audit_{ds_key}_mild85_direct'] = eres['direct']
        ext_reports[f'audit_{ds_key}_mild85_calibrated'] = eres['calibrated']
        ext_reports[f'audit_{ds_key}_mild85_calibrated_on_initial'] = eres['calibrated_on_initial']
        ext_vis_specs.append((ds_key, ld, False))

    vis_summary = export_visual_audit_zh(
        model=model,
        dataset_specs=[('bonai_1024', audit_1024, True), *ext_vis_specs],
        rule=best_rule,
        out_dir=run_dir / 'visual_audit_zh',
        device=device,
        run_name=args.run_name,
        anchor='working_prior',
        worst_per_mode=1 if args.functional_test else 3,
        mid_per_mode=0 if args.functional_test else 1,
        best_per_mode=0 if args.functional_test else 1,
        ext_worst_count=1 if args.functional_test else 4,
    )

    latency = _benchmark_latency_1024(model, device, warmup=1 if args.functional_test else 8, iters=2 if args.functional_test else 20)

    def _macro3(kb: dict, kw: dict, ki: dict) -> dict:
        if not kw or not ki:
            return None
        im = (kb['initial_corrupted_macro_iou'] + kw['initial_corrupted_macro_iou'] + ki['initial_corrupted_macro_iou']) / 3.0
        fm = (kb['final_corrupted_macro_iou'] + kw['final_corrupted_macro_iou'] + ki['final_corrupted_macro_iou']) / 3.0
        cm = (kb['clean_iou'] + kw['clean_iou'] + ki['clean_iou']) / 3.0
        rm = (kb['rgb_only_iou'] + kw['rgb_only_iou'] + ki['rgb_only_iou']) / 3.0
        return {
            'mild85_init_macro_iou': round(im, 6),
            'mild85_final_macro_iou': round(fm, 6),
            'mild85_gain_pp': round((fm - im) * 100.0, 4),
            'clean_macro_iou': round(cm, 6),
            'rgb_only_macro_iou': round(rm, 6),
        }

    report = {
        'run_name': args.run_name,
        'variant': args.variant,
        'total_parameters': total_params,
        'best_epoch': best_ep,
        'protocol': {
            'train_mode': 'native_multisize_bucketed (BONAI 1024 + Inria 1024 + WHU 512)',
            'eval_mode': 'native_ecosystem (BONAI 1024 + WHU 512 + Inria 1024)',
            'input_mode': 'mild85 (~75.6% macro)',
            'stage0_rgb_epochs': s0_ep,
            'min_epochs': min_ep,
            'patience': patience,
            'max_epochs': max_ep,
            'clean_min_calib': args.clean_min_calib,
            'zero_distillation': True,
            'zero_teacher': True,
            'true_per_instance_shift_gt': True,
        },
        'visual_audit_dir': str(run_dir / 'visual_audit_zh'),
        'visual_audit_panels': vis_summary['total_exported_panels'],
        'latency_1024_bf16': latency,
        'clean_threshold_met_on_calib': clean_pass,
        'selected_3action_rule': best_rule,
        'selected_3action_rule_on_initial': best_rule_ini,
        'clean_threshold_met_on_calib_initial': clean_pass_ini,
        'calibrate_1024_mild85_direct': calib_raw,
        'calibrate_1024_mild85_calibrated': calib_cal,
        'calibrate_1024_mild85_calibrated_on_initial': calib_cal_ini,
        'audit_1024_mild85_direct': audit_raw,
        'audit_1024_mild85_calibrated': audit_cal,
        'audit_1024_mild85_calibrated_on_initial': audit_cal_ini,
        **ext_reports,
        'summary_3datasets_direct': _macro3(audit_raw, ext_reports.get('audit_whu_512_mild85_direct'), ext_reports.get('audit_inria_1024_mild85_direct')),
        'summary_3datasets_calibrated': _macro3(audit_cal, ext_reports.get('audit_whu_512_mild85_calibrated'), ext_reports.get('audit_inria_1024_mild85_calibrated')),
        'summary_3datasets_calibrated_on_initial': _macro3(
            audit_cal_ini,
            ext_reports.get('audit_whu_512_mild85_calibrated_on_initial'),
            ext_reports.get('audit_inria_1024_mild85_calibrated_on_initial'),
        ),
    }
    write_json(run_dir / 'final_report.json', report)
    print(
        f'>>> [DONE {args.run_name}] params={total_params/1e6:.2f}M best_ep={best_ep} '
        f'BONAI_cal={audit_cal["final_corrupted_macro_iou"]*100:.2f}%(cln={audit_cal["clean_iou"]*100:.2f}%,rgb={audit_cal["rgb_only_iou"]*100:.2f}%) '
        f'| 3DS_cal={(report.get("summary_3datasets_calibrated") or {}).get("mild85_final_macro_iou", 0.0)*100:.2f}% '
        f'(WHU={(ext_reports.get("audit_whu_512_mild85_calibrated") or {}).get("final_corrupted_macro_iou", 0.0)*100:.2f}%, '
        f'Inria={(ext_reports.get("audit_inria_1024_mild85_calibrated") or {}).get("final_corrupted_macro_iou", 0.0)*100:.2f}%)',
        flush=True,
    )


if __name__ == '__main__':
    main()
