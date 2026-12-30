"""BreakoutHRNet-PolySDF 训练与审核脚本（严格 < 20.0M、零蒸馏零教师、严格原生 1024 与 512、零内存流式 1ms 校准、不导出推理图）。"""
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
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_CODE_ROOT), str(_CODE_ROOT / 'light_correction'), str(_CODE_ROOT / 'shared_eval')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models_breakout import (
    BreakoutHRNetPolySDFNet,
    _boxes_px_to_norm,
    _roi_align_pure,
    _warp_with_pixel_flow,
    compute_truncated_sdf_np,
    extract_contour_vertices_32_np,
)
from visual_audit_zh import stream_calibrate_3action, stream_eval_rules


def _to_dev(val, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if val is None:
        return None
    t = torch.as_tensor(val)
    if dtype is not None:
        t = t.to(dtype=dtype)
    return t.to(device, non_blocking=True)


def _sobel_grad_l1(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dy_p, dy_t = prob[:, :, 1:, :] - prob[:, :, :-1, :], target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_p, dx_t = prob[:, :, :, 1:] - prob[:, :, :, :-1], target[:, :, :, 1:] - target[:, :, :, :-1]
    vy, vx = mask[:, :, 1:, :], mask[:, :, :, 1:]
    return 0.5 * (((dy_p - dy_t).abs() * vy).sum() / vy.sum().clamp_min(1.0) + ((dx_p - dx_t).abs() * vx).sum() / vx.sum().clamp_min(1.0))


def _focal_tversky_bce_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, prior: torch.Tensor | None = None, error_focus: float = 3.0) -> torch.Tensor:
    m, t = (valid > 0.5).float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), t, reduction='none')
    w = m * (1.0 + error_focus * (prior.float() - t).abs()) if (prior is not None and error_focus > 0.0) else m
    loss_bce = (bce * w).sum() / w.sum().clamp_min(1.0)
    p, tm = torch.sigmoid(logits.float()) * m, t * m
    tp = (p * tm).sum(dim=(1, 2, 3))
    fp = (p * (1.0 - tm)).sum(dim=(1, 2, 3))
    fn = ((1.0 - p) * tm).sum(dim=(1, 2, 3))
    tversky = (tp + 1.0) / (tp + 0.35 * fp + 0.65 * fn + 1.0)
    loss_ft = torch.pow((1.0 - tversky).clamp_min(1e-6), 1.33).mean()
    return loss_bce + loss_ft + 1.5 * _sobel_grad_l1(torch.sigmoid(logits.float()), t, m)


def _chamfer_and_smooth_poly_loss(pred_v: torch.Tensor, gt_v: torch.Tensor) -> torch.Tensor:
    """双向 Chamfer 顶点对齐损失 + 闭合多边形边向量二阶平滑正则（鼓励直边与清晰角点）。"""
    # pred_v, gt_v: [N, 32, 2]
    d2 = torch.cdist(pred_v.float(), gt_v.float(), p=2)  # [N, 32, 32]
    chamfer = 0.5 * (d2.amin(dim=2).mean() + d2.amin(dim=1).mean())
    e1 = torch.roll(pred_v.float(), -1, dims=1) - pred_v.float()
    e2 = pred_v.float() - torch.roll(pred_v.float(), 1, dims=1)
    # 轻微鼓励局部共线平滑，防止毛刺抖动
    smooth = ((e1 - e2).pow(2).sum(dim=-1).clamp_min(1e-6).sqrt()).mean()
    return chamfer + 0.05 * smooth


def compute_breakout_loss(
    out: dict,
    prior: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    phys_offset_s4: torch.Tensor | None = None,
    phys_facade_s4: torch.Tensor | None = None,
    has_phys: torch.Tensor | None = None,
    rgb_only_stage: bool = False,
) -> torch.Tensor:
    m, t = (valid > 0.5).float(), target.float()
    H, W = t.shape[-2:]
    loss_rgb = _focal_tversky_bce_loss(out['rgb_logits'], t, valid, prior=None, error_focus=0.0)

    # 1. 公开 3D 几何辅助损失（零教师）
    g = out['geom_out']
    h4, w4 = g['offset_s4'].shape[-2:]
    t_s4 = (F.interpolate(t, size=(h4, w4), mode='area') >= 0.45).float()
    m_s4 = (F.interpolate(m, size=(h4, w4), mode='nearest') > 0.5).float()
    r3d = g['roof_from_3d_s4'].float().clamp(1e-4, 1.0 - 1e-4)
    loss_geom = 0.35 * ((F.binary_cross_entropy(r3d, t_s4, reduction='none') * m_s4).sum() / m_s4.sum().clamp_min(1.0))
    if phys_offset_s4 is not None and has_phys is not None and bool((has_phys > 0.5).any().item()):
        hp = (has_phys.view(-1, 1, 1, 1) > 0.5).float()
        off_gt = F.interpolate(phys_offset_s4.float(), size=(h4, w4), mode='bilinear', align_corners=False)
        m_p, fg_p = m_s4 * hp, t_s4 * m_s4 * hp
        off_l1 = F.smooth_l1_loss(g['offset_s4'].float(), off_gt, reduction='none').mean(dim=1, keepdim=True)
        loss_geom = loss_geom + 0.20 * ((off_l1 * fg_p).sum() / fg_p.sum().clamp_min(1.0))
        mean_off = (off_gt * fg_p).sum(dim=(2, 3)) / fg_p.sum(dim=(2, 3)).clamp_min(1.0)
        vt = (mean_off.norm(dim=1) > 1.0) & (has_phys.view(-1) > 0.5)
        if bool(vt.any().item()):
            loss_geom = loss_geom + 0.20 * (1.0 - (g['scene_tilt'][vt] * F.normalize(mean_off[vt], dim=1, eps=1e-6)).sum(dim=1)).mean()
        if phys_facade_s4 is not None:
            fac_gt = (F.interpolate(phys_facade_s4.float(), size=(h4, w4), mode='nearest') >= 0.5).float()
            loss_geom = loss_geom + 0.30 * ((F.binary_cross_entropy_with_logits(g['facade_logits_s4'].float(), fac_gt, reduction='none') * m_p).sum() / m_p.sum().clamp_min(1.0))
        fp_gt = (_warp_with_pixel_flow(t_s4, -off_gt / 4.0) >= 0.5).float()
        loss_geom = loss_geom + 0.30 * ((F.binary_cross_entropy_with_logits(g['footprint_logits_s4'].float(), fp_gt, reduction='none') * m_p).sum() / m_p.sum().clamp_min(1.0))

    if rgb_only_stage:
        return loss_rgb + loss_geom

    # 2. 主整图纠错损失 + Clean 零改动惩罚
    loss_r1 = _focal_tversky_bce_loss(out['r1_logits'], t, valid, prior=prior, error_focus=3.0)
    loss_r2 = _focal_tversky_bce_loss(out['final_logits'], t, valid, prior=prior, error_focus=3.5)

    err_sum = ((prior.float() - t).abs() * m).sum(dim=(1, 2, 3))
    fg_sum = (t * m).sum(dim=(1, 2, 3)).clamp_min(1.0)
    is_clean = (err_sum / fg_sum < 0.005).float().view(-1, 1, 1, 1)
    clean_m = is_clean * m
    p_r1, p_r2 = torch.sigmoid(out['r1_logits'].float()), torch.sigmoid(out['final_logits'].float())
    loss_clean = (
        ((p_r1 - prior.float()).abs() * clean_m).sum() / clean_m.sum()
        + ((p_r2 - prior.float()).abs() * clean_m).sum() / clean_m.sum()
    ) if float(clean_m.sum().item()) > 1.0 else prior.new_zeros(())

    # 3. 范式跃迁 I：逐栋 4 类误差诊断分流损失 {0:clean, 1:shift, 2:partial, 3:extra_fp}
    loss_router = prior.new_zeros(())
    pri_s4 = (F.interpolate(prior.float(), size=(h4, w4), mode='area') >= 0.45)
    ref_s4 = (t_s4 >= 0.45)
    r_cnt = 0
    for rec in out.get('router_records') or []:
        b = int(rec['batch_idx'])
        logits = rec['logits'].float()
        ys = []
        for _, x0, y0, x1, y1 in rec['boxes_s4']:
            ps = pri_s4[b, 0, y0 : y1 + 1, x0 : x1 + 1]
            rs = ref_s4[b, 0, y0 : y1 + 1, x0 : x1 + 1]
            inter = float((ps & rs).sum().item())
            union = float((ps | rs).sum().item())
            iou = inter / max(1.0, union)
            p_area = float(ps.sum().item())
            r_area = float(rs.sum().item())
            if iou >= 0.93:
                ys.append(0)  # clean
            elif r_area < 2.0 and p_area > 0.0:
                ys.append(3)  # extra_fp
            elif abs(p_area - r_area) / max(1.0, r_area) < 0.25 and iou < 0.80:
                ys.append(1)  # shift
            else:
                ys.append(2)  # partial
        yt = torch.tensor(ys, device=logits.device, dtype=torch.long)
        loss_router = loss_router + F.cross_entropy(logits, yt)
        r_cnt += 1
    if r_cnt > 0:
        loss_router = 0.35 * (loss_router / float(r_cnt))

    # 4. 范式跃迁 IV：空白区漏标中心热图 + 粗框宽高 + 本图 Target Bank 实例二分类核验损失
    loss_blank = prior.new_zeros(())
    bp = out['blank_prop']
    blank_s4 = ((F.interpolate(prior.float(), size=(h4, w4), mode='area') < 0.35).float()) * m_s4
    miss_s4 = (t_s4 > 0.5).float() * blank_s4
    c_tgt = torch.zeros_like(bp['center_logits_s4'].float())
    wh_tgt = torch.zeros_like(bp['wh_px_s4'].float())
    wh_w = torch.zeros_like(c_tgt)
    miss_np = (miss_s4[:, 0].detach().cpu().numpy() > 0.5)
    for b in range(t.shape[0]):
        lbl, n = ndi.label(miss_np[b])
        if n <= 0:
            continue
        for iid in range(1, min(n + 1, 20)):
            ys, xs = np.where(lbl == iid)
            if len(ys) < 2:
                continue
            cy, cx = int(round(ys.mean())), int(round(xs.mean()))
            bh_px = float((ys.max() - ys.min() + 1) * 4.0)
            bw_px = float((xs.max() - xs.min() + 1) * 4.0)
            y0, y1 = max(0, cy - 2), min(h4, cy + 3)
            x0, x1 = max(0, cx - 2), min(w4, cx + 3)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            g_patch = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 2.0).astype(np.float32)
            c_tgt[b, 0, y0:y1, x0:x1] = torch.maximum(c_tgt[b, 0, y0:y1, x0:x1], torch.from_numpy(g_patch).to(t.device))
            wh_tgt[b, 0, cy, cx] = bw_px
            wh_tgt[b, 1, cy, cx] = bh_px
            wh_w[b, 0, cy, cx] = 1.0
    c_log = bp['center_logits_s4'].float()
    c_prob = torch.sigmoid(c_log)
    c_bce = F.binary_cross_entropy_with_logits(c_log, c_tgt, reduction='none')
    c_foc = ((c_tgt - c_prob).abs() ** 2) * c_bce * blank_s4
    loss_blank = loss_blank + 0.40 * (c_foc.sum() / blank_s4.sum().clamp_min(1.0))
    if float(wh_w.sum().item()) > 0.5:
        loss_blank = loss_blank + 0.15 * ((F.smooth_l1_loss(bp['wh_px_s4'].float() / 64.0, wh_tgt / 64.0, reduction='none').mean(dim=1, keepdim=True) * wh_w).sum() / wh_w.sum())

    bv_cnt = 0
    for rec in out.get('blank_verify_records') or []:
        b = int(rec['batch_idx'])
        v_log = rec['logits'].float()
        targets = []
        for x0, y0, x1, y1 in rec['boxes_px']:
            ix0, iy0 = max(0, int(x0)), max(0, int(y0))
            ix1, iy1 = min(W, int(math.ceil(x1))), min(H, int(math.ceil(y1)))
            if ix1 <= ix0 or iy1 <= iy0:
                targets.append(0.0)
            else:
                miss_ratio = float(((t[b, 0, iy0:iy1, ix0:ix1] > 0.5) & (prior[b, 0, iy0:iy1, ix0:ix1] < 0.5)).float().mean().item())
                targets.append(1.0 if miss_ratio >= 0.12 else 0.0)
        yt = torch.tensor(targets, device=v_log.device, dtype=torch.float32)
        loss_blank = loss_blank + 0.35 * F.binary_cross_entropy_with_logits(v_log, yt)
        bv_cnt += 1
    if bv_cnt > 1:
        loss_blank = loss_blank / float(bv_cnt)

    # 5. 范式跃迁 I & II：对象级截断 SDF + Eikonal 正则 + 32 顶点闭合多边形 Chamfer 对齐 + 对象接受门控损失
    loss_roi = prior.new_zeros(())
    roi_cnt = 0
    for rec in out.get('roi_records') or []:
        b = int(rec['batch_idx'])
        boxes = rec['boxes_px']
        b_t = torch.tensor(boxes, device=t.device, dtype=torch.float32)
        bn = _boxes_px_to_norm(b_t, H, W)
        S = rec['sdf_final'].shape[-1]
        gt_rois = _roi_align_pure(t[b : b + 1], bn, out_size=S)  # [N, 1, S, S]
        # 排除邻居区域，只聚焦当前目标建筑真值
        gt_own = (gt_rois > 0.45).float() * (1.0 - (rec['r_nb'] > 0.45).float())
        gt_np = gt_own[:, 0].detach().cpu().numpy()

        sdf_gts, v_gts, acc_gts = [], [], []
        for ri, b20 in enumerate(boxes):
            side_px = max(4.0, b20[2] - b20[0])
            px_per_g = side_px / float(S)
            sdf_gts.append(compute_truncated_sdf_np(gt_np[ri], trunc_px=12.0, px_per_grid=px_per_g))
            v_gts.append(extract_contour_vertices_32_np(gt_np[ri], n_verts=32))
            acc_gts.append(1.0 if float(gt_np[ri].sum()) >= 8.0 else 0.0)

        sdf_gt_t = torch.from_numpy(np.stack(sdf_gts, axis=0)).unsqueeze(1).to(t.device)
        v_gt_t = torch.from_numpy(np.stack(v_gts, axis=0)).to(t.device)
        acc_gt_t = torch.tensor(acc_gts, device=t.device, dtype=torch.float32)

        # 窄带 Smooth-L1 + 零等值线软 IoU + Eikonal 正则
        narrow = (sdf_gt_t.abs() < 0.95).float()
        w_sdf = 1.0 + 2.5 * narrow
        l_sdf = (F.smooth_l1_loss(rec['sdf_final'].float(), sdf_gt_t, reduction='none') * w_sdf).sum() / w_sdf.sum().clamp_min(1.0)
        l_sdf_i = (F.smooth_l1_loss(rec['sdf_init'].float(), sdf_gt_t, reduction='none') * w_sdf).sum() / w_sdf.sum().clamp_min(1.0)
        p_s = rec['sdf_prob'].float()
        inter = (p_s * gt_own).flatten(1).sum(1)
        union = (p_s + gt_own).flatten(1).sum(1)
        l_dice = (1.0 - (2.0 * inter + 1.0) / (union + 1.0)).mean()
        # 显式 32 顶点闭合多边形 Chamfer 对齐损失（仅对存在真屋顶的对象）
        has_obj = acc_gt_t > 0.5
        l_poly = _chamfer_and_smooth_poly_loss(rec['snapped_verts'][has_obj], v_gt_t[has_obj]) if bool(has_obj.any().item()) else prior.new_zeros(())
        l_acc = F.binary_cross_entropy_with_logits(rec['obj_accept_logits'].float(), acc_gt_t)

        loss_roi = loss_roi + 0.40 * (l_sdf + 0.5 * l_sdf_i + 0.5 * l_dice + 0.6 * l_poly + 0.25 * l_acc)
        roi_cnt += 1
    if roi_cnt > 1:
        loss_roi = loss_roi / float(roi_cnt)

    return 1.0 * loss_r2 + 0.5 * loss_r1 + 0.85 * loss_rgb + 0.85 * loss_geom + 2.5 * loss_clean + loss_router + loss_blank + loss_roi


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
        clean_every=4, epoch=epoch, functional_test=functional_test, return_shift_target=False,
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
            clean_ratio=0.25, mild_ratio=0.75, patch_size=sz_512, max_samples_per_epoch=2 if functional_test else 1600,
        )
        loaders.append(('whu_512', _make_loader(whu_ds, 1 if functional_test else bs_512, 0 if functional_test else workers, shuffle=True)))
    if multi_manifest.get('inria_train'):
        inria_ds = ImageMaskRoofEpisodes(
            items=multi_manifest['inria_train'], corrupt_severe_fn=corrupt_severe_fn,
            seed=20261202 + 202, epoch=epoch, training=True, severity='mild85',
            clean_ratio=0.25, mild_ratio=0.75, patch_size=sz_1024, max_samples_per_epoch=2 if functional_test else 800,
        )
        loaders.append(('inria_1024', _make_loader(inria_ds, 1 if functional_test else bs_1024, 0 if functional_test else workers, shuffle=True)))
    return loaders


def main() -> None:
    parser = argparse.ArgumentParser(description='BreakoutHRNet-PolySDF (<20M, Non-VMamba 4-Paradigm) Trainer')
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--multi-data-manifest', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pretrained-w32-file', default=None)
    parser.add_argument('--phys3d-dir', default=None)
    parser.add_argument('--bs-1024', type=int, default=2)
    parser.add_argument('--bs-512', type=int, default=8)
    parser.add_argument('--eff-batch', type=int, default=16)
    parser.add_argument('--eval-batch-1024', type=int, default=2)
    parser.add_argument('--eval-batch-512', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2.0e-4)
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
    model = BreakoutHRNetPolySDFNet(pretrained_w32_file=args.pretrained_w32_file).to(device)
    total_params = model.count_infer_params()
    assert total_params < 20_000_000, f'Hard <20M budget violated: {total_params}'
    print(f'>>> [{args.run_name}] BreakoutHRNet-PolySDF params={total_params/1e6:.2f}M (<20M OK) backbone={model.backbone_info} device={device}', flush=True)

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

            bsz = int(rgb.shape[0])
            with amp_ctx:
                out = model.forward_full(rgb, ini, run_r2=not rgb_only_stage, rgb_only_stage=rgb_only_stage)
            loss = compute_breakout_loss(out, ini, ref, val, phys_off, phys_fac, has_phys, rgb_only_stage)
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
            print(f'[{args.run_name} stage0_hrnet_3d {ep}/{s0_ep}] loss={l0:.4f} ({time.time()-t0:.1f}s)', flush=True)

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
        vm = stream_eval_rules(model, calib_val_fast, device, {'raw': (raw_rule, 'working_prior')})['raw']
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

    # 零内存流式校准与三库原生独立审核（按用户要求不导出推理图）
    best_rule, clean_pass = stream_calibrate_3action(model, calib_1024, device, clean_min=args.clean_min_calib, anchor='working_prior')
    rule_specs = {'direct': (raw_rule, 'working_prior'), 'calibrated': (best_rule, 'working_prior')}
    calib_res = stream_eval_rules(model, calib_1024, device, rule_specs)
    audit_res = stream_eval_rules(model, audit_1024, device, rule_specs)
    calib_raw, calib_cal = calib_res['direct'], calib_res['calibrated']
    audit_raw, audit_cal = audit_res['direct'], audit_res['calibrated']

    ext_reports = {}
    for ds_key, manifest_key, seed_off, bs in (
        ('whu_512', 'whu_val', 301, 1 if args.functional_test else args.eval_batch_512),
        ('inria_1024', 'inria_val', 401, 1 if args.functional_test else args.eval_batch_1024),
    ):
        items = (multi_manifest.get(manifest_key) or [])[:2] if args.functional_test else (multi_manifest.get(manifest_key) or [])
        if not items:
            continue
        ds = ImageMaskRoofEpisodes(items=items, corrupt_severe_fn=corrupt_severe_fn, seed=20261202 + seed_off, training=False, severity='mild85', include_clean=True)
        ld = _make_loader(ds, batch_size=bs, workers=0, shuffle=False)
        eres = stream_eval_rules(model, ld, device, rule_specs)
        ext_reports[f'audit_{ds_key}_mild85_direct'] = eres['direct']
        ext_reports[f'audit_{ds_key}_mild85_calibrated'] = eres['calibrated']

    def _macro3(kb, kw, ki):
        if not kw or not ki:
            return None
        im = (kb['initial_corrupted_macro_iou'] + kw['initial_corrupted_macro_iou'] + ki['initial_corrupted_macro_iou']) / 3.0
        fm = (kb['final_corrupted_macro_iou'] + kw['final_corrupted_macro_iou'] + ki['final_corrupted_macro_iou']) / 3.0
        cm = (kb['clean_iou'] + kw['clean_iou'] + ki['clean_iou']) / 3.0
        rm = (kb['rgb_only_iou'] + kw['rgb_only_iou'] + ki['rgb_only_iou']) / 3.0
        return {'mild85_init_macro_iou': round(im, 6), 'mild85_final_macro_iou': round(fm, 6), 'mild85_gain_pp': round((fm - im) * 100.0, 4), 'clean_macro_iou': round(cm, 6), 'rgb_only_macro_iou': round(rm, 6)}

    report = {
        'run_name': args.run_name,
        'architecture': 'BreakoutHRNet-PolySDF (Non-VMamba HRNet-W18 + Error-Routed 2.0x RoI-SDF + 32-Vertex Circular Poly-Snapping + Blank Instance Target Bank)',
        'backbone_info': model.backbone_info,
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
        'clean_threshold_met_on_calib': clean_pass,
        'selected_3action_rule': best_rule,
        'calibrate_1024_mild85_direct': calib_raw,
        'calibrate_1024_mild85_calibrated': calib_cal,
        'audit_1024_mild85_direct': audit_raw,
        'audit_1024_mild85_calibrated': audit_cal,
        **ext_reports,
        'summary_3datasets_direct': _macro3(audit_raw, ext_reports.get('audit_whu_512_mild85_direct'), ext_reports.get('audit_inria_1024_mild85_direct')),
        'summary_3datasets_calibrated': _macro3(audit_cal, ext_reports.get('audit_whu_512_mild85_calibrated'), ext_reports.get('audit_inria_1024_mild85_calibrated')),
    }
    write_json(run_dir / 'final_report.json', report)
    print(
        f'>>> [DONE {args.run_name}] params={total_params/1e6:.2f}M best_ep={best_ep} '
        f'BONAI_cal={audit_cal["final_corrupted_macro_iou"]*100:.2f}%(cln={audit_cal["clean_iou"]*100:.2f}%,rgb={audit_cal["rgb_only_iou"]*100:.2f}%) '
        f'| 3DS_cal={(report.get("summary_3datasets_calibrated") or {}).get("mild85_final_macro_iou", 0.0)*100:.2f}%',
        flush=True,
    )


if __name__ == '__main__':
    main()
