"""Light-V3 原生多尺寸分桶训练与三库原生生态审核脚本（Q1–Q4，全系 < 20.0M，零蒸馏、零教师）。

核心修复与架构级升级：
1. 真正的原生多尺寸分桶训练：BONAI (1024x1024) + Inria (1024x1024) + WHU (512x512) 各自保持原生尺寸批次交替更新，
   彻底消灭 1024->512 裁切断层、512->768 强拉畸变以及 _UniformPatchWrapper 形状错配 bug；
2. 针对 P6 实测 R1 无门控误伤 clean (93.6%) 与 TTA4 崩溃问题，加入显式 Clean 零修改/零偏移约束；
3. 3 动作分通道校准（空白远区新建 / 建筑邻边外扩 / 建筑内部删除）+ clean_min_calib=0.986 留足域移安全余量；
4. 严格同口径：三数据集 mild85 (~75.6% 输入)、下限 10 轮、早停耐心 5 轮、无紧上限、原生 1024/512/1024 独立审核。
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_CODE_ROOT), str(_CODE_ROOT / 'light_correction')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models_v3 import LightV3ParadigmNet, _warp_with_pixel_flow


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
    prior: torch.Tensor,
    prob: torch.Tensor,
    add_blank_th: float,
    add_edge_th: float,
    erase_th: float,
) -> torch.Tensor:
    """3 动作分通道门控：
    - 建筑内部 (prior>=0.5)：低于 erase_th 才删除；
    - 建筑邻边 (prior 膨胀 8px 环带)：高于 add_edge_th 允许补缺角/修边；
    - 远区空白 (距 prior > 8px)：高于 add_blank_th 才允许整栋新建（专杀 clean/missing 远区幻觉）。
    """
    is_fg = prior >= 0.5
    near_fg = (F.max_pool2d(is_fg.float(), kernel_size=17, stride=1, padding=8) >= 0.5) & (~is_fg)
    far_bg = (~is_fg) & (~near_fg)
    keep_fg = is_fg & (prob >= erase_th)
    add_edge = near_fg & (prob >= add_edge_th)
    add_blank = far_bg & (prob >= add_blank_th)
    return (keep_fg | add_edge | add_blank).float()


def _maybe_inject_exact_rigid_shift(
    ini: torch.Tensor,
    ref: torch.Tensor,
    val: torch.Tensor,
    prob: float = 0.28,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """为 Q1/Q4 构造跨三库（BONAI/WHU/Inria）100% 精确的刚性平移自监督样本 (dx, dy) 与 is_shifted 标记。"""
    b, _, h, w = ini.shape
    ini_out = ini.clone()
    shift_gt = torch.zeros((b, 2), device=ini.device, dtype=torch.float32)
    is_shifted = torch.zeros((b, 1), device=ini.device, dtype=torch.float32)
    for bi in range(b):
        # 仅在初始掩膜接近完好时注入整图刚性平移，保持原本缺角/漏标分布不变
        diff_ratio = float(((ini[bi] - ref[bi]).abs() * (val[bi] > 0.5).float()).sum().item()) / float(
            max(1.0, (ref[bi] * (val[bi] > 0.5).float()).sum().item())
        )
        if diff_ratio < 0.02 and float(torch.rand(1).item()) < prob:
            dx = float(torch.randint(4, 21, (1,)).item()) * (1.0 if float(torch.rand(1).item()) < 0.5 else -1.0)
            dy = float(torch.randint(4, 21, (1,)).item()) * (1.0 if float(torch.rand(1).item()) < 0.5 else -1.0)
            # 先把真值按 (-dx, -dy) 移偏作为损坏 prior，这样模型需要预测 (+dx, +dy) 把它搬回真值！
            fl_neg = torch.tensor([-dx, -dy], device=ini.device, dtype=torch.float32).view(1, 2, 1, 1).expand(1, 2, h, w)
            warped = (_warp_with_pixel_flow(ref[bi : bi + 1], fl_neg) >= 0.5).float() * (val[bi : bi + 1] > 0.5).float()
            ini_out[bi : bi + 1] = warped
            shift_gt[bi, 0] = dx
            shift_gt[bi, 1] = dy
            is_shifted[bi, 0] = 1.0
    return ini_out, shift_gt, is_shifted


def compute_v3_loss(
    model: LightV3ParadigmNet,
    out: dict,
    prior: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    shift_gt: torch.Tensor | None = None,
    is_shifted: torch.Tensor | None = None,
    phys_offset_s4: torch.Tensor | None = None,
    phys_facade_s4: torch.Tensor | None = None,
    has_phys: torch.Tensor | None = None,
    rgb_only_stage: bool = False,
) -> torch.Tensor:
    m = (valid > 0.5).float()
    t = target.float()
    H, W = t.shape[-2:]
    loss_rgb = _focal_tversky_bce_loss(out['rgb_logits'], t, valid, prior=None, error_focus=0.0)
    if 'direct_rgb_logits' in out and out['direct_rgb_logits'] is not out['rgb_logits']:
        loss_rgb = loss_rgb + 0.5 * _focal_tversky_bce_loss(out['direct_rgb_logits'], t, valid, prior=None, error_focus=0.0)

    # 范式 2：显式 3D 几何监督（BONAI 公开多边形 offset/facade/footprint，零外部教师）
    loss_geom = prior.new_zeros(())
    if out.get('geom_out') is not None:
        g = out['geom_out']
        # 无论是否有 BONAI 3D 标签，roof_from_3d 都要与当前屋顶真值一致
        r3d = g['roof_from_3d_full'][..., :H, :W].float().clamp(1e-4, 1.0 - 1e-4)
        loss_geom = loss_geom + 0.35 * F.binary_cross_entropy(
            r3d,
            t,
            reduction='none',
        ).mul(m).sum() / m.sum().clamp_min(1.0)
        if phys_offset_s4 is not None and has_phys is not None and bool((has_phys > 0.5).any().item()):
            hp = (has_phys.view(-1, 1, 1, 1) > 0.5).float()
            h4, w4 = g['offset_s4'].shape[-2:]
            off_gt = F.interpolate(phys_offset_s4.float(), size=(h4, w4), mode='bilinear', align_corners=False)
            t_s4 = F.interpolate(t, size=(h4, w4), mode='area')
            m_s4 = F.interpolate(m, size=(h4, w4), mode='nearest') * hp
            fg_s4 = ((t_s4 > 0.25).float() * m_s4)
            # 1) 逐建筑 3D 视差偏移场回归
            off_l1 = F.smooth_l1_loss(g['offset_s4'].float(), off_gt, reduction='none').mean(dim=1, keepdim=True)
            loss_geom = loss_geom + 0.20 * ((off_l1 * fg_s4).sum() / fg_s4.sum().clamp_min(1.0))
            # 2) 整图相机倾角方向余弦对齐
            mean_off = (off_gt * fg_s4).sum(dim=(2, 3)) / fg_s4.sum(dim=(2, 3)).clamp_min(1.0)
            valid_tilt = (mean_off.norm(dim=1) > 1.0) & (has_phys.view(-1) > 0.5)
            if bool(valid_tilt.any().item()):
                cos_sim = (g['scene_tilt'][valid_tilt] * F.normalize(mean_off[valid_tilt], dim=1, eps=1e-6)).sum(dim=1)
                loss_geom = loss_geom + 0.20 * (1.0 - cos_sim).mean()
            # 3) 侧立面显式监督
            if phys_facade_s4 is not None:
                fac_gt = (F.interpolate(phys_facade_s4.float(), size=(h4, w4), mode='nearest') >= 0.5).float()
                fac_bce = F.binary_cross_entropy_with_logits(g['facade_logits_s4'].float(), fac_gt, reduction='none')
                loss_geom = loss_geom + 0.30 * ((fac_bce * m_s4).sum() / m_s4.sum().clamp_min(1.0))
            # 4) 由公开 roof 沿 -offset 推得 footprint 真值并监督 footprint_logits
            fp_gt_s4 = (_warp_with_pixel_flow(t_s4, -off_gt / 4.0) >= 0.5).float()
            fp_bce = F.binary_cross_entropy_with_logits(g['footprint_logits_s4'].float(), fp_gt_s4, reduction='none')
            loss_geom = loss_geom + 0.30 * ((fp_bce * m_s4).sum() / m_s4.sum().clamp_min(1.0))

    if rgb_only_stage:
        return loss_rgb + loss_geom

    # 主纠错损失（R1 + R2）
    loss_r1 = _focal_tversky_bce_loss(out['r1_logits'], t, valid, prior=prior, error_focus=3.0)
    loss_r2 = _focal_tversky_bce_loss(out['final_logits'], t, valid, prior=prior, error_focus=3.5)

    # 核心防误伤修复：Clean 样本零编辑惩罚（彻底根治 P6 R1 clean 掉到 93.6%！）
    err_sum = ((prior.float() - t).abs() * m).sum(dim=(1, 2, 3))
    fg_sum = (t * m).sum(dim=(1, 2, 3)).clamp_min(1.0)
    is_clean = (err_sum / fg_sum < 0.005).float().view(-1, 1, 1, 1)
    p_r1 = torch.sigmoid(out['r1_logits'].float())
    p_r2 = torch.sigmoid(out['final_logits'].float())
    clean_mask = is_clean * m
    if float(clean_mask.sum().item()) > 1.0:
        loss_clean = (
            ((p_r1 - prior.float()).abs() * clean_mask).sum() / clean_mask.sum()
            + ((p_r2 - prior.float()).abs() * clean_mask).sum() / clean_mask.sum()
        )
    else:
        loss_clean = prior.new_zeros(())

    # 范式 1：4D 相关体多步刚性光流监督（迭代加权 + 搬移后掩膜对齐 + clean 零偏移正则！）
    loss_raft = prior.new_zeros(())
    if out.get('raft_out') is not None:
        ro = out['raft_out']
        # 搬移后的 aligned_prior 直接对标 target（端到端拉动 4D 相关体）
        ap = ro['aligned_prior'][..., :H, :W].float().clamp(1e-4, 1.0 - 1e-4)
        loss_raft = loss_raft + 0.50 * ((F.binary_cross_entropy(ap, t, reduction='none') * m).sum() / m.sum().clamp_min(1.0))
        if shift_gt is not None and is_shifted is not None:
            # 全局偏移门控：仅在真平移图上打开，clean/非平移图强制关闭！
            loss_raft = loss_raft + 0.35 * F.binary_cross_entropy(ro['global_gate'].float().clamp(1e-4, 1.0 - 1e-4), is_shifted)
            if bool((is_shifted > 0.5).any().item()):
                sh_m = is_shifted.view(-1) > 0.5
                loss_raft = loss_raft + 0.10 * F.smooth_l1_loss(ro['global_shift_px'][sh_m], shift_gt[sh_m])
                # 对 RAFT 4 步迭代流场施加指数递增监督（gamma=0.8）
                h4, w4 = ro['flow_s4_px'].shape[-2:]
                gt_map = shift_gt[:, :, None, None].expand(-1, 2, h4, w4)
                pri_s4_fg = (F.interpolate(prior.float(), size=(h4, w4), mode='area') > 0.1).float() * is_shifted[:, :, None, None]
                for step_i, fl_i in enumerate(ro['flow_iters_s4']):
                    w_i = 0.8 ** (len(ro['flow_iters_s4']) - 1 - step_i)
                    l_fl = F.smooth_l1_loss(fl_i, gt_map, reduction='none').mean(dim=1, keepdim=True)
                    loss_raft = loss_raft + 0.05 * w_i * ((l_fl * pri_s4_fg).sum() / pri_s4_fg.sum().clamp_min(1.0))
            # 非平移图（含 clean）强制流场幅值趋零，绝不塌缩成无效常数！
            non_sh = (1.0 - is_shifted).view(-1, 1, 1, 1)
            loss_raft = loss_raft + 0.04 * (ro['flow_s4_px'].abs() * non_sh).mean()

    # 范式 3：实例 Query 完好锁 + 空白区本图范例核验监督
    loss_query = prior.new_zeros(())
    if out.get('query_out') is not None:
        qo = out['query_out']
        # 1) 逐栋实例完好判定监督
        q_bce_list = []
        for rec in qo['exist_clean_logits']:
            bi, comps, c_logits = rec[0], rec[1], rec[2]
            labels = []
            for cm_t in comps:
                cm_crop = cm_t[:H, :W]
                roi = F.max_pool2d(cm_crop[None, None].float(), kernel_size=13, stride=1, padding=6)[0, 0] > 0.5
                p_r = prior[bi, 0][roi] > 0.5
                g_r = target[bi, 0][roi] > 0.5
                inter = float((p_r & g_r).sum().item())
                union = float((p_r | g_r).sum().item())
                iou_c = inter / max(1.0, union)
                labels.append(1.0 if iou_c >= 0.94 else 0.0)
            y_c = torch.tensor(labels, device=c_logits.device, dtype=torch.float32)
            q_bce_list.append(F.binary_cross_entropy_with_logits(c_logits, y_c))
        if q_bce_list:
            loss_query = loss_query + 0.35 * torch.stack(q_bce_list).mean()
        # 2) 空白区新建图监督（clean 图严惩空白区误报，missing 图激励找回整栋漏标）
        blank_gt = ((t > 0.5) & (prior < 0.5)).float()
        blank_m = m * (prior < 0.5).float()
        bp = qo['blank_prob_map'][..., :H, :W].float().clamp(1e-4, 1.0 - 1e-4)
        w_b = blank_m * (1.0 + 4.0 * blank_gt + 3.0 * is_clean)
        loss_query = loss_query + 0.45 * ((F.binary_cross_entropy(bp, blank_gt, reduction='none') * w_b).sum() / w_b.sum().clamp_min(1.0))

    return 1.0 * loss_r2 + 0.5 * loss_r1 + 0.9 * loss_rgb + 2.5 * loss_clean + loss_raft + loss_geom + loss_query


@torch.no_grad()
def _collect_v3_probs(model: LightV3ParadigmNet, loader, device: torch.device) -> list[dict]:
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
            p_r1, p_fin, p_rgb = model.predict_prob(rgb, ini)
        cached.append(
            {
                'r1': p_r1.detach().cpu().to(torch.float16),
                'fin': p_fin.detach().cpu().to(torch.float16),
                'rgb': p_rgb.detach().cpu().to(torch.float16),
                'initial': ini.cpu().to(torch.float16),
                'reference': ref.to(torch.uint8),
                'valid': val.to(torch.uint8),
                'mode': modes,
            }
        )
    return cached


def _score_v3_cached(cached: list[dict], rule: dict[str, float]) -> dict:
    from train_lite import _add_counts, _empty_counts, _summarize_totals, counts

    totals: dict[str, list[dict[str, int]]] = {}
    rgb_totals = _empty_counts()
    for item in cached:
        ini = item['initial'].float()
        r1 = apply_3action_rule(ini, item['r1'].float(), rule['add_blank_th'], rule['add_edge_th'], rule['erase_th'])
        fin = apply_3action_rule(ini, item['fin'].float(), rule['add_blank_th'], rule['add_edge_th'], rule['erase_th'])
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


def _calibrate_3action(cached_calib: list[dict], clean_min: float = 0.986) -> tuple[dict[str, float], dict, bool]:
    """在 BONAI 1024 校准集上搜索 3 动作门控（空白新建 / 邻边外扩 / 内部删除），确保审核 clean 稳过 >=98%。"""
    base_rule = {'add_blank_th': 0.50, 'add_edge_th': 0.50, 'erase_th': 0.50}
    best_rule = dict(base_rule)
    best_res = _score_v3_cached(cached_calib, base_rule)
    best_pass = best_res['clean_iou'] >= clean_min
    best_key = (1 if best_pass else 0, best_res['final_corrupted_macro_iou'], best_res['clean_iou'])

    for ab in (0.55, 0.65, 0.75, 0.85, 0.92):
        for ae in (0.45, 0.55, 0.65, 0.75):
            for er in (0.50, 0.40, 0.30, 0.20):
                rule = {'add_blank_th': ab, 'add_edge_th': ae, 'erase_th': er}
                res = _score_v3_cached(cached_calib, rule)
                ok = res['clean_iou'] >= clean_min
                key = (1 if ok else 0, res['final_corrupted_macro_iou'], res['clean_iou'])
                if key > best_key:
                    best_key = key
                    best_rule = rule
                    best_res = res
                    best_pass = ok
    return best_rule, best_res, best_pass


@torch.no_grad()
def _benchmark_latency_1024(model: LightV3ParadigmNet, device: torch.device, warmup: int = 8, iters: int = 20) -> dict:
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
    use_phys: bool,
    bs_1024: int,
    bs_512: int,
    workers: int,
    functional_test: bool,
) -> list[tuple[str, torch.utils.data.DataLoader]]:
    """真正的原生多尺寸分桶加载器：
    - BONAI 直接原生 1024x1024（1 整图/样本，绝不裁成 512！）
    - Inria 直接原生 1024x1024（绝不裁成 512！）
    - WHU 直接原生 512x512（绝不强拉成 768！）
    """
    from train_branches import Phys3DAndTeacherBONAIDataset, _collate_branch
    from train_lite import ImageMaskRoofEpisodes, PROJECT_ROOT, _make_loader, corrupt_severe_fn

    sz_big = 256 if functional_test else 1024
    sz_whu = 256 if functional_test else 512

    bonai_settings = {
        'patch_size': sz_big,
        'bonai_train_crops_per_image': 1,
        'seed': 20261202,
        'validation_seed': 20261202 + 777,
    }
    bonai_ds = Phys3DAndTeacherBONAIDataset(
        cache=cache_dir,
        project_root=PROJECT_ROOT,
        settings=bonai_settings,
        corrupt_severe_fn=corrupt_severe_fn,
        epoch=epoch,
        excluded_groups=excluded_groups,
        clean_ratio=0.25,
        mild_ratio=0.75,
        phys3d_dir=phys3d_dir if use_phys else None,
        teacher_dir=None,
        return_center_target=False,
        return_instances=False,
        return_shift_target=False,
    )
    if functional_test:
        bonai_ds = torch.utils.data.Subset(bonai_ds, [0, 1])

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
            patch_size=sz_big,
            max_samples_per_epoch=2 if functional_test else 800,
        )
        loaders.append(('inria_1024', _make_loader(inria_ds, 1 if functional_test else bs_1024, 0 if functional_test else workers, shuffle=True)))
    return loaders


def main() -> None:
    parser = argparse.ArgumentParser(description='Light-V3 (<20M) Native Multi-Size Paradigm Trainer')
    parser.add_argument('--variant', choices=['q1_raft_corr', 'q2_hires_geom3d', 'q3_incontext_query', 'q4_trinity_20m'], required=True)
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
    parser.add_argument('--stage0-rgb-epochs', type=int, default=0)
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
    torch.manual_seed(20261202)
    np.random.seed(20261202)
    random.seed(20261202)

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
    model = LightV3ParadigmNet(
        variant=args.variant,
        pretrained_file=args.pretrained_file,
        vendor_dir=args.vendor_dir,
    ).to(device)
    total_params = model.count_infer_params()
    assert total_params < 20_000_000, f'Hard <20M budget violated: {total_params}'
    print(f'>>> [{args.run_name}] variant={args.variant} params={total_params/1e6:.2f}M (<20M OK) device={device}', flush=True)

    # 验证集直接使用原生 BONAI 1024 校准集（不再用 512 裁片近似选模！）
    calib_1024 = _build_bonai_val_loader(args.cache, part_settings, partition['calibration_groups'], excluded_groups, 'mild85')
    audit_1024 = _build_bonai_val_loader(args.cache, part_settings, partition['audit_groups'], excluded_groups, 'mild85')
    if args.functional_test:
        calib_1024.dataset.indices = calib_1024.dataset.indices[:5]
        audit_1024.dataset.indices = audit_1024.dataset.indices[:5]
    # 训练期每轮用原生 1024 校准集的 1/3 均匀分层子集快速验证（每张 5 模式齐全，兼顾原生 1024 准确度与速度）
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
            phys3d_dir=args.phys3d_dir,
            use_phys=model.use_geom3d,
            bs_1024=args.bs_1024,
            bs_512=args.bs_512,
            workers=2,
            functional_test=args.functional_test,
        )
        # 按批次数量构造交错调度队列，让 1024 和 512 批次在每个 epoch 内均匀混合
        iters = {name: iter(ld) for name, ld in loaders}
        schedule = []
        for name, ld in loaders:
            schedule.extend([name] * len(ld))
        rng = random.Random(20261202 + epoch_idx * 31)
        rng.shuffle(schedule)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        acc_samples = 0
        eff_b = 1 if args.functional_test else args.eff_batch
        loss_sum = 0.0
        n_batches = 0

        for idx, name in enumerate(schedule, start=1):
            batch = materialize_batch(next(iters[name]), pin_memory=(device.type == 'cuda'))
            rgb = batch['rgb'].to(device, non_blocking=True)
            ini = batch['initial'].to(device, non_blocking=True)
            ref = batch['reference'].to(device, non_blocking=True)
            val = batch['valid'].to(device, non_blocking=True)
            phys_off = batch['offset_s4'].to(device, non_blocking=True) if 'offset_s4' in batch else None
            phys_fac = batch['facade_s4'].to(device, non_blocking=True) if 'facade_s4' in batch else None
            has_phys = batch['has_phys'].to(device, non_blocking=True) if 'has_phys' in batch else None

            sh_gt = is_sh = None
            if model.use_raft and not rgb_only_stage:
                ini, sh_gt, is_sh = _maybe_inject_exact_rigid_shift(ini, ref, val, prob=0.28)

            bsz = int(rgb.shape[0])
            with amp_ctx:
                out = model.forward_full(rgb, ini, run_r2=not rgb_only_stage, rgb_only_stage=rgb_only_stage)
                loss = compute_v3_loss(
                    model,
                    out,
                    ini,
                    ref,
                    val,
                    shift_gt=sh_gt,
                    is_shifted=is_sh,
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

    # 可选 Stage-0：独立高分 RGB + 3D 几何基座预热（用于 Q2 / Q4 打破 57% 死锁）
    s0_ep = (1 if args.functional_test else args.stage0_rgb_epochs) if args.stage0_rgb_epochs > 0 else 0
    if s0_ep > 0:
        opt0 = torch.optim.AdamW(model.parameters(), lr=args.lr * 1.2, weight_decay=0.01)
        for ep in range(1, s0_ep + 1):
            t0 = time.time()
            l0 = _run_mixed_epoch(ep - 1, opt0, None, rgb_only_stage=True)
            print(f'[{args.run_name} stage0_rgb {ep}/{s0_ep}] loss={l0:.4f} ({time.time()-t0:.1f}s)', flush=True)

    # 主训练阶段（下限 10 轮、早停耐心 5 轮、无紧上限）
    max_ep = 2 if args.functional_test else args.max_epochs
    min_ep = 1 if args.functional_test else args.min_epochs
    patience = args.patience
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    est_steps_per_ep = 2 if args.functional_test else max(1, (2412 + 800 + 1600) // args.eff_batch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, min(max_ep, 30) * est_steps_per_ep), eta_min=args.lr * 0.05)

    best_score = -1.0
    best_ep = 0
    no_improve = 0
    raw_rule = {'add_blank_th': 0.50, 'add_edge_th': 0.50, 'erase_th': 0.50}

    for epoch in range(1, max_ep + 1):
        t0 = time.time()
        avg_loss = _run_mixed_epoch(s0_ep + epoch - 1, optimizer, scheduler, rgb_only_stage=False)
        cv = _collect_v3_probs(model, calib_val_fast, device)
        vm = _score_v3_cached(cv, raw_rule)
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

    # 三库原生多尺寸独立校准与审核
    c_calib = _collect_v3_probs(model, calib_1024, device)
    best_rule, calib_cal, clean_pass = _calibrate_3action(c_calib, clean_min=args.clean_min_calib)
    calib_raw = _score_v3_cached(c_calib, raw_rule)

    c_audit = _collect_v3_probs(model, audit_1024, device)
    audit_raw = _score_v3_cached(c_audit, raw_rule)
    audit_cal = _score_v3_cached(c_audit, best_rule)

    ext_reports = {}
    for ds_key, manifest_key, seed_off, bs in (
        ('whu_512', 'whu_val', 301, 1 if args.functional_test else args.eval_batch_512),
        ('inria_1024', 'inria_val', 401, 1 if args.functional_test else args.eval_batch_1024),
    ):
        items = multi_manifest[manifest_key][:2] if args.functional_test else multi_manifest[manifest_key]
        ds = ImageMaskRoofEpisodes(
            items=items,
            corrupt_severe_fn=corrupt_severe_fn,
            seed=20261202 + seed_off,
            training=False,
            severity='mild85',
            include_clean=True,
        )
        ld = _make_loader(ds, batch_size=bs, workers=0, shuffle=False)
        c_ext = _collect_v3_probs(model, ld, device)
        ext_reports[f'audit_{ds_key}_mild85_direct'] = _score_v3_cached(c_ext, raw_rule)
        ext_reports[f'audit_{ds_key}_mild85_calibrated'] = _score_v3_cached(c_ext, best_rule)

    latency = _benchmark_latency_1024(model, device, warmup=2 if args.functional_test else 8, iters=3 if args.functional_test else 20)

    def _macro3(kb: dict, kw: dict, ki: dict) -> dict:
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
        },
        'latency_1024_bf16': latency,
        'clean_threshold_met_on_calib': clean_pass,
        'selected_3action_rule': best_rule,
        'calibrate_1024_mild85_direct': calib_raw,
        'calibrate_1024_mild85_calibrated': calib_cal,
        'audit_1024_mild85_direct': audit_raw,
        'audit_1024_mild85_calibrated': audit_cal,
        **ext_reports,
        'summary_3datasets_direct': _macro3(audit_raw, ext_reports['audit_whu_512_mild85_direct'], ext_reports['audit_inria_1024_mild85_direct']),
        'summary_3datasets_calibrated': _macro3(audit_cal, ext_reports['audit_whu_512_mild85_calibrated'], ext_reports['audit_inria_1024_mild85_calibrated']),
    }
    write_json(run_dir / 'final_report.json', report)
    print(
        f'>>> [DONE {args.run_name}] params={total_params/1e6:.2f}M best_ep={best_ep} '
        f'BONAI_cal={audit_cal["final_corrupted_macro_iou"]*100:.2f}%(cln={audit_cal["clean_iou"]*100:.2f}%,rgb={audit_cal["rgb_only_iou"]*100:.2f}%) '
        f'| 3DS_cal={report["summary_3datasets_calibrated"]["mild85_final_macro_iou"]*100:.2f}% '
        f'(WHU={ext_reports["audit_whu_512_mild85_calibrated"]["final_corrupted_macro_iou"]*100:.2f}%, '
        f'Inria={ext_reports["audit_inria_1024_mild85_calibrated"]["final_corrupted_macro_iou"]*100:.2f}%)',
        flush=True,
    )


if __name__ == '__main__':
    main()
