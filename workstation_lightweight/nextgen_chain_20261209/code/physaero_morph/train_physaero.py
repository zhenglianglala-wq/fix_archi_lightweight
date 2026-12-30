"""PhysAero-MorphNet 跨领域新一代架构训练审核脚本（严格 < 20.0M、零蒸馏零教师、严格原生 1024 与 512、1ms 校准 + 中文诊错图集）。"""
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

from models_physaero import PhysAeroMorphNet, _compute_sobel_edges, _warp_with_pixel_flow
from visual_audit_zh import export_visual_audit_zh, fast_calibrate_3action, score_cached_fast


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


def _focal_tversky_bce_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, prior: torch.Tensor | None = None, error_focus: float = 3.0) -> torch.Tensor:
    m = (valid > 0.5).float()
    t = target.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), t, reduction='none')
    w = m * (1.0 + error_focus * (prior.float() - t).abs()) if (prior is not None and error_focus > 0.0) else m
    loss_bce = (bce * w).sum() / w.sum().clamp_min(1.0)
    p = torch.sigmoid(logits.float()) * m
    tm = t * m
    tp = (p * tm).sum(dim=(1, 2, 3))
    fp = (p * (1.0 - tm)).sum(dim=(1, 2, 3))
    fn = ((1.0 - p) * tm).sum(dim=(1, 2, 3))
    tversky = (tp + 1.0) / (tp + 0.35 * fp + 0.65 * fn + 1.0)
    loss_ft = torch.pow((1.0 - tversky).clamp_min(1e-6), 1.33).mean()
    return loss_bce + loss_ft + 1.5 * _sobel_grad_l1(torch.sigmoid(logits.float()), t, m)


def _maybe_augment_clean_whole_shift(ini, ref, val, st, sa, sw, prob: float = 0.18):
    b, _, h, w = ini.shape
    ini_o, st_o, sa_o, sw_o = ini.clone(), st.clone(), sa.clone(), sw.clone()
    sh, sw_dim = st_o.shape[-2:]
    for bi in range(b):
        err_r = float(((ini[bi] - ref[bi]).abs() * (val[bi] > 0.5).float()).sum().item()) / float(max(1.0, (ref[bi] * (val[bi] > 0.5).float()).sum().item()))
        if err_r < 0.005 and float(torch.rand(1).item()) < prob:
            dx = float(torch.randint(4, 21, (1,)).item()) * (1.0 if float(torch.rand(1).item()) < 0.5 else -1.0)
            dy = float(torch.randint(4, 21, (1,)).item()) * (1.0 if float(torch.rand(1).item()) < 0.5 else -1.0)
            fl_neg = torch.tensor([-dx, -dy], device=ini.device, dtype=torch.float32).view(1, 2, 1, 1).expand(1, 2, h, w)
            warped = (_warp_with_pixel_flow(ref[bi : bi + 1], fl_neg) >= 0.5).float() * (val[bi : bi + 1] > 0.5).float()
            ini_o[bi : bi + 1] = warped
            both_s4 = ((F.avg_pool2d(torch.maximum(ref[bi : bi + 1], warped), 4, 4) > 0.05).float())[0, 0]
            if both_s4.shape != (sh, sw_dim):
                both_s4 = F.interpolate(both_s4[None, None], size=(sh, sw_dim), mode='nearest')[0, 0]
            bm = both_s4 > 0.5
            st_o[bi, 0, bm] = dx
            st_o[bi, 1, bm] = dy
            sa_o[bi, 0, bm] = 1.0
            sw_o[bi, 0, bm] = 1.0
    return ini_o, st_o, sa_o, sw_o


def compute_physaero_loss(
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
    bss = out['bss_out']
    man = out['man_out']

    # 1. 纯 RGB 主分割损失
    loss_rgb = _focal_tversky_bce_loss(out['rgb_logits'], t, valid, prior=None, error_focus=0.0)

    # 2. 语音盲源分离 3 项物理约束（4 源联合监督 + 能量守恒重构 + 4x4 Gram 矩阵正交分离）
    src_log = bss['source_logits_s2'][..., : (H + 1) // 2, : (W + 1) // 2].float()
    src_prob = bss['source_probs_s2'][..., : (H + 1) // 2, : (W + 1) // 2].float()
    h2, w2 = src_log.shape[-2:]
    t_s2 = (F.interpolate(t, size=(h2, w2), mode='area') >= 0.45).float()
    m_s2 = (F.interpolate(m, size=(h2, w2), mode='nearest') > 0.5).float()

    # 构造 4 源监督目标：0=roof, 1=facade(BONAI公开), 2=在线难负例阴影/硬地, 3=易背景
    p_easy_det = src_prob[:, 3:4].detach()
    near_roof_s2 = (F.max_pool2d(t_s2, kernel_size=9, stride=1, padding=4) > 0.5).float()
    hard_bg_gt = ((1.0 - t_s2) * ((p_easy_det < 0.70) | (near_roof_s2 > 0.5)).float())
    fac_gt_s2 = torch.zeros_like(t_s2)
    if phys_facade_s4 is not None and has_phys is not None and bool((has_phys > 0.5).any().item()):
        hp2 = (has_phys.view(-1, 1, 1, 1) > 0.5).float()
        fac_gt_s2 = (F.interpolate(phys_facade_s4.float(), size=(h2, w2), mode='nearest') >= 0.5).float() * hp2 * (1.0 - t_s2)
    cls_tgt = torch.full((t_s2.shape[0], h2, w2), 3, device=t.device, dtype=torch.long)  # 默认 easy_bg
    cls_tgt[hard_bg_gt[:, 0] > 0.5] = 2
    cls_tgt[fac_gt_s2[:, 0] > 0.5] = 1
    cls_tgt[t_s2[:, 0] > 0.5] = 0
    ce_map = F.cross_entropy(src_log, cls_tgt, reduction='none')
    w_ce = m_s2[:, 0] * (1.0 + 1.5 * t_s2[:, 0] + 2.5 * fac_gt_s2[:, 0] + 1.5 * hard_bg_gt[:, 0])
    loss_bss_ce = (ce_map * w_ce).sum() / w_ce.sum().clamp_min(1.0)
    # 屋顶源额外边界锐化
    loss_bss_roof = _sobel_grad_l1(src_prob[:, 0:1], t_s2, m_s2)
    # 能量守恒混合重构损失
    loss_bss_recon = F.smooth_l1_loss(bss['recon_s2'].float(), bss['mix_s2'].detach().float())
    # 4 源原型 Gram 矩阵正交分离损失 ||P P^T - I_4||_F^2（非对角项推向 0）
    pn = F.normalize(bss['source_protos'].float(), dim=-1, eps=1e-6)  # [B, 4, D]
    gram = torch.bmm(pn, pn.transpose(1, 2))  # [B, 4, 4]
    eye4 = torch.eye(4, device=t.device, dtype=torch.float32).unsqueeze(0)
    off_diag = (gram - eye4) * (1.0 - eye4)
    loss_bss_ortho = (off_diag ** 2).mean()
    loss_bss = 0.70 * loss_bss_ce + 0.50 * loss_bss_roof + 0.25 * loss_bss_recon + 0.20 * loss_bss_ortho

    # 3. 曼哈顿双倍角方向场自监督（零额外标注：在真实屋顶轮廓像素上对齐边界切向双倍角）
    g_t = _compute_sobel_edges(t_s2)  # [B, 2, H2, W2] = (gx, gy)
    gx, gy = g_t[:, 0], g_t[:, 1]
    gnorm2 = gx * gx + gy * gy
    edge_m = (gnorm2 > 0.05).float() * m_s2[:, 0]
    if float(edge_m.sum().item()) > 4.0:
        # 边界切向 (-gy, gx) -> 双倍角 (cos 2θ, sin 2θ) = ((gy^2 - gx^2)/|g|^2, -2*gx*gy/|g|^2)
        gt_c2 = (gy * gy - gx * gx) / gnorm2.clamp_min(1e-5)
        gt_s2 = (-2.0 * gx * gy) / gnorm2.clamp_min(1e-5)
        pred_d2 = man['orient_double_s2'][..., :h2, :w2].float()
        cos_o = (pred_d2[:, 0] * gt_c2 + pred_d2[:, 1] * gt_s2).clamp(-1.0, 1.0)
        loss_orient = 0.25 * (((1.0 - cos_o) * edge_m).sum() / edge_m.sum().clamp_min(1.0))
    else:
        loss_orient = loss_rgb * 0.0

    # 4. 公开 3D 视差几何一致性损失
    geom = bss['geom_out']
    h4, w4 = geom['offset_s4'].shape[-2:]
    t_s4 = (F.interpolate(t, size=(h4, w4), mode='area') >= 0.45).float()
    m_s4 = (F.interpolate(m, size=(h4, w4), mode='nearest') > 0.5).float()
    r3d = geom['roof_from_3d_s4'].float().clamp(1e-4, 1.0 - 1e-4)
    loss_geom = 0.35 * ((F.binary_cross_entropy(r3d, t_s4, reduction='none') * m_s4).sum() / m_s4.sum().clamp_min(1.0))
    if phys_offset_s4 is not None and has_phys is not None and bool((has_phys > 0.5).any().item()):
        hp = (has_phys.view(-1, 1, 1, 1) > 0.5).float()
        off_gt = F.interpolate(phys_offset_s4.float(), size=(h4, w4), mode='bilinear', align_corners=False)
        m_p = m_s4 * hp
        fg_p = t_s4 * m_p
        off_l1 = F.smooth_l1_loss(geom['offset_s4'].float(), off_gt, reduction='none').mean(dim=1, keepdim=True)
        loss_geom = loss_geom + 0.20 * ((off_l1 * fg_p).sum() / fg_p.sum().clamp_min(1.0))
        mean_off = (off_gt * fg_p).sum(dim=(2, 3)) / fg_p.sum(dim=(2, 3)).clamp_min(1.0)
        vt = (mean_off.norm(dim=1) > 1.0) & (has_phys.view(-1) > 0.5)
        if bool(vt.any().item()):
            loss_geom = loss_geom + 0.20 * (1.0 - (geom['scene_tilt'][vt] * F.normalize(mean_off[vt], dim=1, eps=1e-6)).sum(dim=1)).mean()
        fp_gt = (_warp_with_pixel_flow(t_s4, -off_gt / 4.0) >= 0.5).float()
        loss_geom = loss_geom + 0.30 * ((F.binary_cross_entropy_with_logits(geom['footprint_logits_s4'].float(), fp_gt, reduction='none') * m_p).sum() / m_p.sum().clamp_min(1.0))

    if rgb_only_stage:
        return loss_rgb + loss_bss + loss_orient + loss_geom

    # 5. 主纠错损失（PDE 终态 R1 + s1 亚像素抛光 R2 + Clean 零改动）
    loss_r1 = _focal_tversky_bce_loss(out['r1_logits'], t, valid, prior=prior, error_focus=3.0)
    loss_r2 = _focal_tversky_bce_loss(out['final_logits'], t, valid, prior=prior, error_focus=3.5)

    err_sum = ((prior.float() - t).abs() * m).sum(dim=(1, 2, 3))
    fg_sum = (t * m).sum(dim=(1, 2, 3)).clamp_min(1.0)
    is_clean = (err_sum / fg_sum < 0.005).float().view(-1, 1, 1, 1)
    clean_m = is_clean * m
    p_r1 = torch.sigmoid(out['r1_logits'].float())
    p_r2 = torch.sigmoid(out['final_logits'].float())
    loss_clean = (
        ((p_r1 - prior.float()).abs() * clean_m).sum() / clean_m.sum()
        + ((p_r2 - prior.float()).abs() * clean_m).sum() / clean_m.sum()
    ) if float(clean_m.sum().item()) > 1.0 else prior.new_zeros(())

    # 6. 真实逐实例平流配准监督（仅在 is_clean 压零流场）
    ro = out['raft_out']
    ap = ro['aligned_prior'][..., :H, :W].float().clamp(1e-4, 1.0 - 1e-4)
    loss_raft = 0.45 * ((F.binary_cross_entropy(ap, t, reduction='none') * m).sum() / m.sum().clamp_min(1.0))
    if shift_target_s4 is not None and shift_active_s4 is not None and shift_weight_s4 is not None:
        st = F.interpolate(shift_target_s4.float(), size=(h4, w4), mode='nearest')
        sa = (F.interpolate(shift_active_s4.float(), size=(h4, w4), mode='nearest') > 0.5).float()
        sw = F.interpolate(shift_weight_s4.float(), size=(h4, w4), mode='nearest')
        sup_m = ((sa > 0.5) | (sw > 0.1)).float() * m_s4
        if float(sup_m.sum().item()) > 1.0:
            wf = (1.0 + 3.0 * sa) * sup_m
            for step_i, fl_i in enumerate(ro['flow_iters_s4']):
                wi = 0.8 ** (len(ro['flow_iters_s4']) - 1 - step_i)
                l_fl = F.smooth_l1_loss(fl_i.float(), st, reduction='none', beta=1.5).mean(dim=1, keepdim=True)
                loss_raft = loss_raft + 0.08 * wi * ((l_fl * wf).sum() / wf.sum().clamp_min(1.0))
            loss_raft = loss_raft + 0.12 * ((F.smooth_l1_loss(ro['flow_s4_px'].float(), st, reduction='none', beta=1.5).mean(dim=1, keepdim=True) * wf).sum() / wf.sum().clamp_min(1.0))
            loss_raft = loss_raft + 0.30 * ((F.binary_cross_entropy(ro['warp_gate_s4'].float().clamp(1e-4, 1.0 - 1e-4), sa, reduction='none') * sup_m).sum() / sup_m.sum().clamp_min(1.0))
        bsz = st.shape[0]
        tgt_g_xy, tgt_g_gate = st.new_zeros((bsz, 2)), st.new_zeros((bsz, 1))
        for bi in range(bsz):
            am, fm = sa[bi, 0] > 0.5, sw[bi, 0] > 0.1
            if int(am.sum().item()) >= 8 and int(fm.sum().item()) >= 8:
                dx_v, dy_v = st[bi, 0, am], st[bi, 1, am]
                std_xy = float((dx_v.std() + dy_v.std()).item()) if dx_v.numel() > 1 else 0.0
                if std_xy < 2.2 and (float(am.sum().item()) / float(fm.sum().item())) >= 0.20:
                    tgt_g_xy[bi, 0], tgt_g_xy[bi, 1], tgt_g_gate[bi, 0] = dx_v.mean(), dy_v.mean(), 1.0
        loss_raft = loss_raft + 0.30 * F.binary_cross_entropy(ro['global_gate'].float().clamp(1e-4, 1.0 - 1e-4), tgt_g_gate)
        has_g = tgt_g_gate[:, 0] > 0.5
        if bool(has_g.any().item()):
            loss_raft = loss_raft + 0.10 * F.smooth_l1_loss(ro['global_shift_px'][has_g], tgt_g_xy[has_g], beta=1.5)
    clean_s4 = is_clean * m_s4
    if float(clean_s4.sum().item()) > 1.0:
        loss_raft = loss_raft + 0.06 * ((ro['flow_s4_px'].float().abs().mean(dim=1, keepdim=True) * clean_s4).sum() / clean_s4.sum())

    # 7. ARD-PDE 演化轨迹监督 + 边缘刹停墙监督 + 势能弹簧监督 + 空白目标纯度监督
    po = out['pde_out']
    loss_pde = prior.new_zeros(())
    for si, u_k in enumerate(po['u_steps_s2']):
        uk = u_k[..., :h2, :w2].float().clamp(1e-4, 1.0 - 1e-4)
        wk = 0.7 ** (len(po['u_steps_s2']) - 1 - si)
        loss_pde = loss_pde + 0.18 * wk * ((F.binary_cross_entropy(uk, t_s2, reduction='none') * m_s2).sum() / m_s2.sum().clamp_min(1.0))

    # 边缘刹停导率墙：真实屋顶轮廓处 g→0，内部/远背景平坦区 g→1
    gt_edge_wall = (gnorm2.unsqueeze(1) > 0.05).float()
    g_pred = po['edge_stop_s2'][..., :h2, :w2].float().clamp(1e-4, 1.0 - 1e-4)
    w_edge = m_s2 * (1.0 + 3.0 * gt_edge_wall)
    loss_pde = loss_pde + 0.25 * ((F.binary_cross_entropy(g_pred, 1.0 - gt_edge_wall, reduction='none') * w_edge).sum() / w_edge.sum().clamp_min(1.0))

    # 势能信任弹簧：u_adv 与真值一致处 trust→1（锁死），存在错标邻域 trust→0（放开演化）
    u_adv_s2 = F.interpolate(out['working_prior'].detach().float(), size=(h2, w2), mode='area')
    err_s2 = (F.max_pool2d(((u_adv_s2 - t_s2).abs() > 0.25).float(), kernel_size=3, stride=1, padding=1) > 0.5).float()
    trust_pred = po['trust_s2'][..., :h2, :w2].float().clamp(1e-4, 1.0 - 1e-4)
    w_tr = m_s2 * (1.0 + 1.5 * is_clean + 1.5 * err_s2)
    loss_pde = loss_pde + 0.30 * ((F.binary_cross_entropy(trust_pred, 1.0 - err_s2, reduction='none') * w_tr).sum() / w_tr.sum().clamp_min(1.0))

    # 空白区目标库纯度监督
    blank_s2 = ((u_adv_s2 < 0.35).float()) * m_s2
    blank_gt = ((t_s2 > 0.5) & (u_adv_s2 < 0.35)).float()
    if float(blank_s2.sum().item()) > 1.0:
        w_bp = blank_s2 * (1.0 + 4.0 * blank_gt + 3.0 * is_clean * (1.0 - blank_gt))
        bp_log = po['blank_purity_logits_s2'][..., :h2, :w2].float()
        loss_pde = loss_pde + 0.40 * ((F.binary_cross_entropy_with_logits(bp_log, blank_gt, reduction='none') * w_bp).sum() / w_bp.sum().clamp_min(1.0))

    return 1.0 * loss_r2 + 0.5 * loss_r1 + 0.8 * loss_rgb + loss_bss + loss_orient + 0.85 * loss_geom + 2.5 * loss_clean + loss_raft + loss_pde


@torch.no_grad()
def _collect_probs(model: PhysAeroMorphNet, loader, device: torch.device) -> list[dict]:
    model.eval()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    cached = []
    for batch in loader:
        rgb = torch.as_tensor(batch['rgb'], device=device, dtype=torch.float32)
        ini = torch.as_tensor(batch['initial'], device=device, dtype=torch.float32)
        ref = torch.as_tensor(batch['reference'], dtype=torch.float32)
        val = torch.as_tensor(batch['valid'], dtype=torch.float32)
        with amp:
            p_r1, p_fin, p_rgb, w_pri = model.predict_prob(rgb, ini)
        cached.append({
            'r1': p_r1.detach().cpu().to(torch.float16),
            'fin': p_fin.detach().cpu().to(torch.float16),
            'rgb': p_rgb.detach().cpu().to(torch.float16),
            'wpri': w_pri.detach().cpu().to(torch.float16),
            'initial': ini.cpu().to(torch.float16),
            'reference': ref.to(torch.uint8),
            'valid': val.to(torch.uint8),
            'mode': list(batch['mode']),
        })
    return cached


def _make_warmup_cosine_scheduler(optimizer, warmup_steps: int, decay_steps: int, min_factor: float = 0.05):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(0.1, float(step + 1) / float(warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, decay_steps))
        if prog >= 1.0:
            return min_factor
        return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _build_native_1024_512_loaders(cache_dir, multi_manifest, excluded_groups, epoch, phys3d_dir, bs_1024, bs_512, workers, functional_test):
    """严格原生 1024 与 512，无动态缩放。"""
    from train_branches import Phys3DAndTeacherBONAIDataset, _collate_branch
    from train_lite import ImageMaskRoofEpisodes, PROJECT_ROOT, _make_loader, corrupt_severe_fn

    sz_1024 = 256 if functional_test else 1024
    sz_512 = 256 if functional_test else 512
    bonai_ds = Phys3DAndTeacherBONAIDataset(
        cache=cache_dir, project_root=PROJECT_ROOT,
        settings={'patch_size': sz_1024, 'train_crops_per_image': 1, 'seed': 20261202, 'validation_seed': 20261202 + 777},
        excluded_groups=excluded_groups, phys3d_dir=phys3d_dir, teacher_dir=None,
        clean_every=4, epoch=epoch, functional_test=functional_test, return_shift_target=True,
    )
    bonai_ld = torch.utils.data.DataLoader(
        bonai_ds, batch_size=1 if functional_test else bs_1024, shuffle=True,
        num_workers=0 if functional_test else workers, pin_memory=torch.cuda.is_available(),
        collate_fn=_collate_branch, drop_last=not functional_test,
    )
    loaders = [('bonai_1024', bonai_ld)]
    if multi_manifest.get('whu_train'):
        whu_ds = ImageMaskRoofEpisodes(
            items=multi_manifest['whu_train'], corrupt_severe_fn=corrupt_severe_fn,
            seed=20261202 + 101, epoch=epoch, training=True, severity='mild85',
            clean_ratio=0.25, mild_ratio=0.75, return_shift_target=True,
            patch_size=sz_512, max_samples_per_epoch=2 if functional_test else 1600,
        )
        loaders.append(('whu_512', _make_loader(whu_ds, 1 if functional_test else bs_512, 0 if functional_test else workers, shuffle=True)))
    if multi_manifest.get('inria_train'):
        inria_ds = ImageMaskRoofEpisodes(
            items=multi_manifest['inria_train'], corrupt_severe_fn=corrupt_severe_fn,
            seed=20261202 + 202, epoch=epoch, training=True, severity='mild85',
            clean_ratio=0.25, mild_ratio=0.75, return_shift_target=True,
            patch_size=sz_1024, max_samples_per_epoch=2 if functional_test else 800,
        )
        loaders.append(('inria_1024', _make_loader(inria_ds, 1 if functional_test else bs_1024, 0 if functional_test else workers, shuffle=True)))
    return loaders


def main() -> None:
    parser = argparse.ArgumentParser(description='PhysAero-MorphNet (<20M) Next-Gen Cross-Domain Trainer')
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

    from train_lite import ImageMaskRoofEpisodes, _build_bonai_val_loader, _make_loader, configure_runtime, corrupt_severe_fn, materialize_batch, prepare_partition, write_json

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
    model = PhysAeroMorphNet(pretrained_file=args.pretrained_file, vendor_dir=args.vendor_dir).to(device)
    total_params = model.count_infer_params()
    assert total_params < 20_000_000, f'Hard <20M budget violated: {total_params}'
    print(f'>>> [{args.run_name}] PhysAeroMorphNet params={total_params/1e6:.2f}M (<20M OK) device={device}', flush=True)

    calib_1024 = _build_bonai_val_loader(args.cache, part_settings, partition['calibration_groups'], excluded_groups, 'mild85')
    audit_1024 = _build_bonai_val_loader(args.cache, part_settings, partition['audit_groups'], excluded_groups, 'mild85')
    calib_val_fast = _build_bonai_val_loader(args.cache, part_settings, partition['calibration_groups'], excluded_groups, 'mild85')
    if args.functional_test:
        calib_1024.dataset.indices = calib_1024.dataset.indices[:5]
        audit_1024.dataset.indices = audit_1024.dataset.indices[:5]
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
        loaders = _build_native_1024_512_loaders(
            args.cache, multi_manifest, excluded_groups, epoch_idx, args.phys3d_dir,
            args.bs_1024, args.bs_512, 2, args.functional_test,
        )
        iters = {name: iter(ld) for name, ld in loaders}
        schedule = []
        for name, ld in loaders:
            schedule.extend([name] * len(ld))
        random.Random(20261209 + epoch_idx * 31).shuffle(schedule)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        acc_samples, loss_sum, n_batches = 0, 0.0, 0
        eff_b = 1 if args.functional_test else args.eff_batch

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

            if (not rgb_only_stage) and (st_s4 is not None):
                ini, st_s4, sa_s4, sw_s4 = _maybe_augment_clean_whole_shift(ini, ref, val, st_s4, sa_s4, sw_s4, prob=0.18)

            bsz = int(rgb.shape[0])
            with amp_ctx:
                out = model.forward_full(rgb, ini, run_r2=not rgb_only_stage, rgb_only_stage=rgb_only_stage)
                loss = compute_physaero_loss(out, ini, ref, val, st_s4, sa_s4, sw_s4, phys_off, phys_fac, has_phys, rgb_only_stage)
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

    s0_ep = (1 if args.functional_test else args.stage0_rgb_epochs) if args.stage0_rgb_epochs > 0 else 0
    if s0_ep > 0:
        opt0 = torch.optim.AdamW(model.parameters(), lr=args.lr * 1.2, weight_decay=0.01)
        est_s0 = 2 if args.functional_test else max(1, (2412 + 800 + 1600) // args.eff_batch)
        sch0 = _make_warmup_cosine_scheduler(opt0, max(1, est_s0 // 2), max(1, s0_ep * est_s0), 0.25)
        for ep in range(1, s0_ep + 1):
            t0 = time.time()
            l0 = _run_mixed_epoch(ep - 1, opt0, sch0, rgb_only_stage=True)
            print(f'[{args.run_name} stage0_bss_orient {ep}/{s0_ep}] loss={l0:.4f} ({time.time()-t0:.1f}s)', flush=True)

    max_ep = 2 if args.functional_test else args.max_epochs
    min_ep = 1 if args.functional_test else args.min_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    est_steps = 2 if args.functional_test else max(1, (2412 + 800 + 1600) // args.eff_batch)
    scheduler = _make_warmup_cosine_scheduler(optimizer, max(1, est_steps), max(1, 35 * est_steps), 0.05)

    best_score, best_ep, no_improve = -1.0, 0, 0
    raw_rule = {'add_blank_th': 0.50, 'add_edge_th': 0.50, 'erase_th': 0.50}

    for epoch in range(1, max_ep + 1):
        t0 = time.time()
        avg_loss = _run_mixed_epoch(s0_ep + epoch - 1, optimizer, scheduler, rgb_only_stage=False)
        cv = _collect_probs(model, calib_val_fast, device)
        vm = score_cached_fast(cv, raw_rule, anchor='working_prior')
        cor_v, cln_v, rgb_v = vm['final_corrupted_macro_iou'], vm['clean_iou'], vm['rgb_only_iou']
        score = 0.75 * cor_v + 0.25 * cln_v - (max(0.0, 0.975 - cln_v) * 0.5)
        dt = time.time() - t0
        rec = {'epoch': epoch, 'loss': round(avg_loss, 5), 'val1024_cor_iou': round(cor_v, 6), 'val1024_clean_iou': round(cln_v, 6), 'val1024_rgb_iou': round(rgb_v, 6), 'score': round(score, 6), 'seconds': round(dt, 1)}
        with hist_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print(f'[{args.run_name} ep {epoch}/{max_ep}] loss={avg_loss:.4f} val1024_cor={cor_v*100:.2f}% clean={cln_v*100:.2f}% rgb={rgb_v*100:.2f}% score={score:.4f} ({dt:.1f}s)', flush=True)
        if score > best_score + 1e-4:
            best_score, best_ep, no_improve = score, epoch, 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'score': score}, best_path)
        else:
            no_improve += 1
            if epoch >= min_ep and no_improve >= args.patience:
                print(f'>>> [{args.run_name}] Early stopped at ep {epoch} (best ep={best_ep}, score={best_score:.4f})', flush=True)
                break

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=False)['model'], strict=True)

    c_calib = _collect_probs(model, calib_1024, device)
    best_rule, calib_cal, clean_pass = fast_calibrate_3action(c_calib, clean_min=args.clean_min_calib, anchor='working_prior')
    best_rule_ini, calib_cal_ini, clean_pass_ini = fast_calibrate_3action(c_calib, clean_min=args.clean_min_calib, anchor='initial')
    calib_raw = score_cached_fast(c_calib, raw_rule, anchor='working_prior')

    c_audit = _collect_probs(model, audit_1024, device)
    audit_raw = score_cached_fast(c_audit, raw_rule, anchor='working_prior')
    audit_cal = score_cached_fast(c_audit, best_rule, anchor='working_prior')
    audit_cal_ini = score_cached_fast(c_audit, best_rule_ini, anchor='initial')

    ext_reports = {}
    ext_vis_specs = []
    for ds_key, manifest_key, seed_off, bs in (
        ('whu_512', 'whu_val', 301, 1 if args.functional_test else args.eval_batch_512),
        ('inria_1024', 'inria_val', 401, 1 if args.functional_test else args.eval_batch_1024),
    ):
        items = multi_manifest[manifest_key][:2] if args.functional_test else multi_manifest[manifest_key]
        ds = ImageMaskRoofEpisodes(items=items, corrupt_severe_fn=corrupt_severe_fn, seed=20261202 + seed_off, training=False, severity='mild85', include_clean=True)
        ld = _make_loader(ds, batch_size=bs, workers=0, shuffle=False)
        c_ext = _collect_probs(model, ld, device)
        ext_reports[f'audit_{ds_key}_mild85_direct'] = score_cached_fast(c_ext, raw_rule, anchor='working_prior')
        ext_reports[f'audit_{ds_key}_mild85_calibrated'] = score_cached_fast(c_ext, best_rule, anchor='working_prior')
        ext_reports[f'audit_{ds_key}_mild85_calibrated_on_initial'] = score_cached_fast(c_ext, best_rule_ini, anchor='initial')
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

    def _macro3(kb, kw, ki):
        im = (kb['initial_corrupted_macro_iou'] + kw['initial_corrupted_macro_iou'] + ki['initial_corrupted_macro_iou']) / 3.0
        fm = (kb['final_corrupted_macro_iou'] + kw['final_corrupted_macro_iou'] + ki['final_corrupted_macro_iou']) / 3.0
        cm = (kb['clean_iou'] + kw['clean_iou'] + ki['clean_iou']) / 3.0
        rm = (kb['rgb_only_iou'] + kw['rgb_only_iou'] + ki['rgb_only_iou']) / 3.0
        return {'mild85_init_macro_iou': round(im, 6), 'mild85_final_macro_iou': round(fm, 6), 'mild85_gain_pp': round((fm - im) * 100.0, 4), 'clean_macro_iou': round(cm, 6), 'rgb_only_macro_iou': round(rm, 6)}

    report = {
        'run_name': args.run_name,
        'architecture': 'PhysAeroMorphNet (4-Source BSS + Manhattan Oriented Strip + Neural ARD-PDE + Energy Well)',
        'total_parameters': total_params,
        'best_epoch': best_ep,
        'protocol': {
            'train_mode': 'strict_native_1024_and_512_no_dynamic_resize',
            'eval_mode': 'native_ecosystem (BONAI 1024 + WHU 512 + Inria 1024)',
            'input_mode': 'mild85 (~75.6% macro)',
            'stage0_rgb_epochs': s0_ep,
            'min_epochs': min_ep,
            'patience': args.patience,
            'max_epochs': max_ep,
            'clean_min_calib': args.clean_min_calib,
            'zero_distillation': True,
            'zero_teacher': True,
        },
        'visual_audit_dir': str(run_dir / 'visual_audit_zh'),
        'visual_audit_panels': vis_summary['total_exported_panels'],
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
        'summary_3datasets_direct': _macro3(audit_raw, ext_reports['audit_whu_512_mild85_direct'], ext_reports['audit_inria_1024_mild85_direct']),
        'summary_3datasets_calibrated': _macro3(audit_cal, ext_reports['audit_whu_512_mild85_calibrated'], ext_reports['audit_inria_1024_mild85_calibrated']),
        'summary_3datasets_calibrated_on_initial': _macro3(audit_cal_ini, ext_reports['audit_whu_512_mild85_calibrated_on_initial'], ext_reports['audit_inria_1024_mild85_calibrated_on_initial']),
    }
    write_json(run_dir / 'final_report.json', report)
    print(
        f'>>> [DONE {args.run_name}] params={total_params/1e6:.2f}M best_ep={best_ep} '
        f'BONAI_cal={audit_cal["final_corrupted_macro_iou"]*100:.2f}%(cln={audit_cal["clean_iou"]*100:.2f}%,rgb={audit_cal["rgb_only_iou"]*100:.2f}%) '
        f'| 3DS_cal={report["summary_3datasets_calibrated"]["mild85_final_macro_iou"]*100:.2f}% '
        f'| vis={vis_summary["total_exported_panels"]} panels',
        flush=True,
    )


if __name__ == '__main__':
    main()
