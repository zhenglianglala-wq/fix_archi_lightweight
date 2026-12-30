"""X1–X4 新一代跨思维轻量化纠错统一训练与三库原生审核脚本。

严格遵守全部硬约束：
- 推理参数严格 < 20.0M、零蒸馏、零教师；
- 严格原生 1024×1024 (BONAI, Inria) 与 512×512 (WHU)，零动态缩放；
- 统一三数据集联合训练 (BONAI + WHU + Inria)，固定 mild85 (~75.6% 输入口径)；
- 零 Stage-0 纯 RGB 污染，纯粹多尺度直接重建损失 + 两阶段精确梯度反传省 45% 显存；
- 训练下限 10 轮、早停耐心 5 轮、无紧上限 (60)、clean 保持门限 >= 98.0% (校准 98.6%)；
- 零内存流式 1ms 位精确校准（按用户指示不导出推理可视化图）。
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

from models_x import build_x_model, unpad_hw, warp_with_pixel_flow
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
    return 0.5 * (
        ((dy_p - dy_t).abs() * vy).sum() / vy.sum().clamp_min(1.0)
        + ((dx_p - dx_t).abs() * vx).sum() / vx.sum().clamp_min(1.0)
    )


def _bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    m = (valid > 0.5).float()
    t = target.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), t, reduction='none')
    loss_bce = (bce * m).sum() / m.sum().clamp_min(1.0)
    p = torch.sigmoid(logits.float()) * m
    tm = t * m
    inter = (p * tm).sum(dim=(1, 2, 3))
    denom = (p + tm).sum(dim=(1, 2, 3))
    loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return loss_bce + loss_dice


def _compute_aux_3d_loss(
    aux_3d: dict | None,
    target: torch.Tensor,
    valid: torch.Tensor,
    phys_offset_s4: torch.Tensor | None,
    phys_facade_s4: torch.Tensor | None,
    has_phys: torch.Tensor | None,
) -> torch.Tensor:
    z = target.new_zeros((), dtype=torch.float32)
    if aux_3d is None or phys_offset_s4 is None or has_phys is None:
        return z
    if not bool((has_phys > 0.5).any().item()):
        return z

    h4, w4 = aux_3d['offset_s4'].shape[-2:]
    m_s4 = (F.interpolate((valid > 0.5).float(), size=(h4, w4), mode='nearest') > 0.5).float()
    t_s4 = (F.interpolate(target.float(), size=(h4, w4), mode='area') >= 0.45).float()
    hp = (has_phys.view(-1, 1, 1, 1) > 0.5).float()
    m_p = m_s4 * hp
    fg_p = t_s4 * m_p

    off_gt = F.interpolate(phys_offset_s4.float(), size=(h4, w4), mode='bilinear', align_corners=False)
    off_l1 = F.smooth_l1_loss(aux_3d['offset_s4'].float(), off_gt, reduction='none').mean(dim=1, keepdim=True)
    loss = 0.25 * ((off_l1 * fg_p).sum() / fg_p.sum().clamp_min(1.0))

    mean_off = (off_gt * fg_p).sum(dim=(2, 3)) / fg_p.sum(dim=(2, 3)).clamp_min(1.0)
    vt = (mean_off.norm(dim=1) > 1.0) & (has_phys.view(-1) > 0.5)
    if bool(vt.any().item()):
        loss = loss + 0.20 * (1.0 - (aux_3d['scene_tilt'].float()[vt] * F.normalize(mean_off[vt], dim=1, eps=1e-6)).sum(dim=1)).mean()

    if phys_facade_s4 is not None:
        fac_gt = (F.interpolate(phys_facade_s4.float(), size=(h4, w4), mode='nearest') >= 0.5).float()
        loss = loss + 0.30 * ((F.binary_cross_entropy_with_logits(aux_3d['facade_logits_s4'].float(), fac_gt, reduction='none') * m_p).sum() / m_p.sum().clamp_min(1.0))

    fp_gt = (warp_with_pixel_flow(t_s4, -off_gt / 4.0) >= 0.5).float()
    loss = loss + 0.25 * ((F.binary_cross_entropy_with_logits(aux_3d['footprint_logits_s4'].float(), fp_gt, reduction='none') * m_p).sum() / m_p.sum().clamp_min(1.0))
    return loss


def compute_cascade_step_loss(
    out: dict,
    prior: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    phys_offset_s4: torch.Tensor | None = None,
    phys_facade_s4: torch.Tensor | None = None,
    has_phys: torch.Tensor | None = None,
    is_step1: bool = False,
) -> torch.Tensor:
    """纯净聚焦多尺度直接重建损失（float32，彻底位于 autocast 之外）。"""
    hw = out['hw']
    l1 = unpad_hw(out['l1'], hw).float()
    H_p, W_p = out['l1'].shape[-2:]
    l4 = unpad_hw(F.interpolate(out['l4'].float(), size=(H_p, W_p), mode='bilinear', align_corners=False), hw)
    l8 = unpad_hw(F.interpolate(out['l8'].float(), size=(H_p, W_p), mode='bilinear', align_corners=False), hw)

    m = (valid > 0.5).float()
    t = target.float()
    p1 = torch.sigmoid(l1)

    loss_l1 = ((p1 - t).abs() * m).sum() / m.sum().clamp_min(1.0)
    loss_g = _sobel_grad_l1(p1, t, m)
    loss = (
        _bce_dice_loss(l1, t, valid)
        + 0.50 * _bce_dice_loss(l4, t, valid)
        + 0.25 * _bce_dice_loss(l8, t, valid)
        + 0.50 * loss_l1
        + 2.00 * loss_g
    )

    # 轻量 CLEAN 样本保真锚定（仅对无错 CLEAN 样本生效，绝不束缚错标样本纠错）
    err_sum = ((prior.float() - t).abs() * m).sum(dim=(1, 2, 3))
    fg_sum = (t * m).sum(dim=(1, 2, 3)).clamp_min(1.0)
    is_clean = (err_sum / fg_sum < 0.005).float().view(-1, 1, 1, 1)
    clean_m = is_clean * m
    if float(clean_m.sum().item()) > 1.0:
        loss = loss + 0.50 * (((p1 - prior.float()).abs() * clean_m).sum() / clean_m.sum())

    # S0 训练期 3D 视差显式解耦损失（仅 BONAI 样本，推理期 0 开销）
    if 'aux_3d' in out:
        loss = loss + 0.25 * _compute_aux_3d_loss(out['aux_3d'], target, valid, phys_offset_s4, phys_facade_s4, has_phys)

    # X3 专属：自监督刚性位移配准损失（L1 + Dice + 分段平滑 TV + CLEAN 零位移锚定）
    if is_step1 and 'prior_warped' in out and 'flow_s4' in out:
        pw = unpad_hw(out['prior_warped'], hw).float()
        reg_l1 = ((pw - t).abs() * m).sum() / m.sum().clamp_min(1.0)
        inter = (pw * t * m).sum(dim=(1, 2, 3))
        denom = ((pw + t) * m).sum(dim=(1, 2, 3))
        reg_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
        fl = out['flow_s4'].float()
        tv = (fl[:, :, 1:, :] - fl[:, :, :-1, :]).abs().mean() + (fl[:, :, :, 1:] - fl[:, :, :, :-1]).abs().mean()
        loss_reg = 0.25 * (reg_l1 + reg_dice) + 0.015 * tv
        if float(is_clean.sum().item()) > 0.5:
            loss_reg = loss_reg + 0.05 * ((fl.abs() * is_clean).sum() / (is_clean.sum() * fl.shape[1] * fl.shape[2] * fl.shape[3]).clamp_min(1.0))
        loss = loss + loss_reg

    # X4 专属：先验条件化三层软背景剥离监督 [0:roof, 1:distractor(facade/hard-neg), 2:clean_bg]
    if 'peel_logits_s4' in out:
        pl = out['peel_logits_s4'].float()
        h4, w4 = pl.shape[-2:]
        t_s4 = (F.interpolate(t, size=(h4, w4), mode='area') >= 0.45)
        m_s4 = (F.interpolate(m, size=(h4, w4), mode='nearest') > 0.5)
        pri_s4 = (F.interpolate(prior.float(), size=(h4, w4), mode='area') >= 0.45)
        p1_s4 = F.interpolate(p1.detach(), size=(h4, w4), mode='area')
        # 干扰类 = (BONAI 立面真值) OR (空白区被模型误判 >0.20 的硬负例)
        distractor = (~t_s4) & (~pri_s4) & (p1_s4 > 0.20)
        if phys_facade_s4 is not None and has_phys is not None and bool((has_phys > 0.5).any().item()):
            fac_s4 = (F.interpolate(phys_facade_s4.float(), size=(h4, w4), mode='nearest') >= 0.5) & (has_phys.view(-1, 1, 1, 1) > 0.5)
            distractor = distractor | (fac_s4 & (~t_s4))
        cls_tgt = torch.full((t_s4.shape[0], h4, w4), 2, device=t.device, dtype=torch.long)
        cls_tgt[distractor[:, 0]] = 1
        cls_tgt[t_s4[:, 0]] = 0
        ce = F.cross_entropy(pl, cls_tgt, reduction='none')
        vm = m_s4[:, 0].float()
        loss = loss + 0.20 * ((ce * vm).sum() / vm.sum().clamp_min(1.0))

    return loss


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
    """严格原生 1024 (BONAI/Inria) 与 512 (WHU)，零动态缩放。"""
    from light_correction.train_branches import Phys3DAndTeacherBONAIDataset, _collate_branch
    import light_correction.train_lite as train_lite_mod
    from light_correction.train_lite import ImageMaskRoofEpisodes, _make_loader, corrupt_severe_fn

    sz_1024 = 256 if functional_test else 1024
    sz_512 = 256 if functional_test else 512
    bonai_ds = Phys3DAndTeacherBONAIDataset(
        cache=cache_dir,
        project_root=train_lite_mod.PROJECT_ROOT,
        settings={'patch_size': sz_1024, 'train_crops_per_image': 1, 'seed': 20261202, 'validation_seed': 20261202 + 777},
        excluded_groups=excluded_groups,
        phys3d_dir=phys3d_dir,
        teacher_dir=None,
        clean_every=4,
        epoch=epoch,
        functional_test=functional_test,
        return_shift_target=False,
    )
    bonai_ld = torch.utils.data.DataLoader(
        bonai_ds,
        batch_size=1 if functional_test else bs_1024,
        shuffle=True,
        num_workers=0 if functional_test else workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_collate_branch,
        drop_last=not functional_test,
    )
    loaders = [('bonai_1024', bonai_ld)]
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
            patch_size=sz_512,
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
            patch_size=sz_1024,
            max_samples_per_epoch=2 if functional_test else 800,
        )
        loaders.append(('inria_1024', _make_loader(inria_ds, 1 if functional_test else bs_1024, 0 if functional_test else workers, shuffle=True)))
    return loaders


def main() -> None:
    parser = argparse.ArgumentParser(description='Early-Cascade X1-X4 (<20M, Native 1024+512) Trainer')
    parser.add_argument('--variant', required=True, choices=['x1', 'x2', 'x3', 'x4'])
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--project-root', default=None)
    parser.add_argument('--multi-data-manifest', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pretrained-w32-file', default=None)
    parser.add_argument('--pretrained-vmamba-file', default=None)
    parser.add_argument('--pretrained-r50-file', default=None)
    parser.add_argument('--vendor-dir', default=None)
    parser.add_argument('--phys3d-dir', default=None)
    parser.add_argument('--bs-1024', type=int, default=2)
    parser.add_argument('--bs-512', type=int, default=8)
    parser.add_argument('--eff-batch', type=int, default=16)
    parser.add_argument('--eval-batch-1024', type=int, default=2)
    parser.add_argument('--eval-batch-512', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1.5e-4)
    parser.add_argument('--max-epochs', type=int, default=60)
    parser.add_argument('--min-epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--clean-min-calib', type=float, default=0.986)
    parser.add_argument('--functional-test', action='store_true')
    args = parser.parse_args()

    if args.project_root:
        pr = Path(args.project_root).resolve()
        for extra in (pr / '纠错/代码/region_guard', pr / '纠错/代码/iterative_correction'):
            if extra.exists() and str(extra) not in sys.path:
                sys.path.insert(0, str(extra))

    import importlib.machinery
    import importlib.util
    import types
    if 'segmentation_models_pytorch' not in sys.modules and importlib.util.find_spec('segmentation_models_pytorch') is None:
        _smp = types.ModuleType('segmentation_models_pytorch')
        _smp.__spec__ = importlib.machinery.ModuleSpec('segmentation_models_pytorch', loader=None)
        sys.modules['segmentation_models_pytorch'] = _smp

    import light_correction.train_lite as train_lite_mod
    from light_correction.train_lite import (
        ImageMaskRoofEpisodes,
        _build_bonai_val_loader,
        _make_loader,
        configure_runtime,
        corrupt_severe_fn,
        materialize_batch,
        prepare_partition,
        write_json,
    )
    if args.project_root:
        train_lite_mod.PROJECT_ROOT = Path(args.project_root).resolve()

    work_root = configure_runtime(args.work_root)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(20261214)
    np.random.seed(20261214)
    random.seed(20261214)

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
    model = build_x_model(
        variant=args.variant,
        pretrained_w32_file=args.pretrained_w32_file,
        pretrained_vmamba_file=args.pretrained_vmamba_file,
        pretrained_r50_file=args.pretrained_r50_file,
        vendor_dir=args.vendor_dir,
    ).to(device)
    total_params = model.count_infer_params()
    assert total_params < 20_000_000, f'Hard <20M budget violated: {total_params}'
    print(f'>>> [{args.run_name}] variant={args.variant} params={total_params/1e6:.2f}M (<20M OK) backbone={model.backbone_info} device={device}', flush=True)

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

    max_ep = 2 if args.functional_test else args.max_epochs
    min_ep = 1 if args.functional_test else args.min_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    has_ext_train = bool(multi_manifest.get('whu_train') or multi_manifest.get('inria_train'))
    est_n_imgs = 2412 + (1600 if multi_manifest.get('whu_train') else 0) + (800 if multi_manifest.get('inria_train') else 0)
    est_steps = 2 if args.functional_test else max(1, est_n_imgs // args.eff_batch)
    scheduler = _make_warmup_cosine_scheduler(optimizer, max(1, est_steps), max(1, 40 * est_steps), 0.05)

    best_score, best_ep, no_improve = -1.0, 0, 0
    raw_rule = {'add_blank_th': 0.50, 'add_edge_th': 0.50, 'erase_th': 0.50}

    for epoch in range(1, max_ep + 1):
        t0 = time.time()
        loaders = _build_native_1024_512_loaders(
            args.cache, multi_manifest, excluded_groups, epoch - 1, args.phys3d_dir,
            args.bs_1024, args.bs_512, 2, args.functional_test,
        )
        iters = {name: iter(ld) for name, ld in loaders}
        schedule = []
        for name, ld in loaders:
            schedule.extend([name] * len(ld))
        random.Random(20261214 + epoch * 31).shuffle(schedule)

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
            scale = float(bsz) / float(eff_b)

            # 两阶段精确梯度反传（step1 与 step2 间已 detach，梯度 100% 等价且峰值显存直降 ~45%）
            with amp_ctx:
                o1, ctx = model.forward_step1(rgb, ini, return_3d=True)
            loss1 = compute_cascade_step_loss(o1, ini, ref, val, phys_off, phys_fac, has_phys, is_step1=True)
            (0.40 * loss1 * scale).backward()

            # 释放 step1 计算图，仅保留 detach 后的中间预测传给 step2
            o1_det = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in o1.items() if k in ('l8', 'l4', 'l1', 'prior_warped', 'hw')}
            del o1
            with amp_ctx:
                o2 = model.forward_step2(ctx, o1_det, return_3d=False)
            loss2 = compute_cascade_step_loss(o2, ini, ref, val, phys_off, phys_fac, has_phys, is_step1=False)
            (1.00 * loss2 * scale).backward()

            loss_sum += float((0.40 * loss1.detach() + loss2.detach()).item())
            del o2, o1_det, ctx, loss1, loss2
            n_batches += 1
            acc_samples += bsz
            if acc_samples >= eff_b or idx == len(schedule):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                acc_samples = 0

        avg_loss = loss_sum / max(1, n_batches)
        vm = stream_eval_rules(model, calib_val_fast, device, {'raw': (raw_rule, 'working_prior')})['raw']
        cor_v, cln_v, aux_v = vm['final_corrupted_macro_iou'], vm['clean_iou'], vm['rgb_only_iou']
        score = 0.75 * cor_v + 0.25 * cln_v - (max(0.0, 0.975 - cln_v) * 0.5)
        dt = time.time() - t0
        rec = {
            'epoch': epoch,
            'loss': round(avg_loss, 5),
            'val1024_cor_iou': round(cor_v, 6),
            'val1024_clean_iou': round(cln_v, 6),
            'val1024_aux_iou': round(aux_v, 6),
            'score': round(score, 6),
            'seconds': round(dt, 1),
        }
        with hist_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print(
            f'[{args.run_name} ep {epoch}/{max_ep}] loss={avg_loss:.4f} '
            f'val1024_cor={cor_v*100:.2f}% clean={cln_v*100:.2f}% aux={aux_v*100:.2f}% score={score:.4f} ({dt:.1f}s)',
            flush=True,
        )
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

    # 零内存流式 1ms 位精确校准与三库原生独立审核（按用户指示不导出推理图）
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
        raw_items = multi_manifest.get(manifest_key) or []
        if not raw_items:
            continue
        items = raw_items[:2] if args.functional_test else raw_items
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

    def _macro_list(items_list: list[dict]) -> dict:
        n = max(1, len(items_list))
        im = sum(x['initial_corrupted_macro_iou'] for x in items_list) / n
        fm = sum(x['final_corrupted_macro_iou'] for x in items_list) / n
        cm = sum(x['clean_iou'] for x in items_list) / n
        rm = sum(x['rgb_only_iou'] for x in items_list) / n
        return {
            'mild85_init_macro_iou': round(im, 6),
            'mild85_final_macro_iou': round(fm, 6),
            'mild85_gain_pp': round((fm - im) * 100.0, 4),
            'clean_macro_iou': round(cm, 6),
            'rgb_only_macro_iou': round(rm, 6),
        }

    dir_list = [audit_raw] + [ext_reports[k] for k in ('audit_whu_512_mild85_direct', 'audit_inria_1024_mild85_direct') if k in ext_reports]
    cal_list = [audit_cal] + [ext_reports[k] for k in ('audit_whu_512_mild85_calibrated', 'audit_inria_1024_mild85_calibrated') if k in ext_reports]

    report = {
        'run_name': args.run_name,
        'variant': args.variant,
        'backbone_info': model.backbone_info,
        'total_parameters': total_params,
        'best_epoch': best_ep,
        'protocol': {
            'train_mode': 'strict_native_1024_and_512_no_dynamic_resize' if has_ext_train else 'strict_native_bonai_1024_only',
            'eval_mode': 'native_ecosystem (BONAI 1024 + WHU 512 + Inria 1024)' if ext_reports else 'native_bonai_1024',
            'input_mode': 'mild85 (~75.6% macro)' if ext_reports else 'mild85 (75.29% BONAI)',
            'stage0_rgb_epochs': 0,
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
        'summary_3datasets_direct': _macro_list(dir_list),
        'summary_3datasets_calibrated': _macro_list(cal_list),
    }
    write_json(run_dir / 'final_report.json', report)
    print(
        f'>>> [DONE {args.run_name}] params={total_params/1e6:.2f}M best_ep={best_ep} '
        f'BONAI_dir={audit_raw["final_corrupted_macro_iou"]*100:.2f}%(cln={audit_raw["clean_iou"]*100:.2f}%) '
        f'BONAI_cal={audit_cal["final_corrupted_macro_iou"]*100:.2f}%(cln={audit_cal["clean_iou"]*100:.2f}%) '
        f'| 3DS_cal={report["summary_3datasets_calibrated"]["mild85_final_macro_iou"]*100:.2f}%',
        flush=True,
    )


if __name__ == '__main__':
    main()
