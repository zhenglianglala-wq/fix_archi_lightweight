"""PureLite-V2 (P1 -> P4) 纯轻量化无蒸馏三数据集联合训练、校准与独立审核统一入口。

严格锁定约束：
- 全程锁死轻量主骨干 Lite-VMamba-T（推理总参 15.7M–16.3M），零蒸馏、零教师模型；
- 三数据集联合训练（BONAI 4824 + WHU 1600 + Inria 1600 = 8024 样本/轮）；
- 统一输入口径（0.00% 漂移）：BONAI 75.29% / WHU 74.77% / Inria 76.75% / 三库均 75.60%；
- clean 校准门槛 0.983（保障独立审核 clean >= 98.0%）；全部验证/审核 loader workers=0 防死锁。
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parents[1]
for extra in (CODE_DIR, CODE_DIR / 'region_guard', CODE_DIR / 'iterative_correction'):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from light_correction.losses import GLLightCorrectionLoss, proposal_correction_loss
from light_correction.mild_corrupt import DualTierRoofEpisodes
from light_correction.multi_dataset import ImageMaskRoofEpisodes
from light_correction.purelite_v2 import (
    PureLiteV2Corrector,
    global_fft_shift_loss,
    instance_clean_lock_loss,
)
from light_correction.roofpeel_boxsdf import (
    blank_recovery_loss,
    compute_roi_box_sdf_loss,
    two_layer_peel_loss,
)
from light_correction.train_branches import (
    Phys3DAndTeacherBONAIDataset,
    _collate_branch,
    evaluate_with_oracle_curve,
)
from light_correction.train_lite import (
    _build_bonai_val_loader,
    _build_calibration_grid,
    _compute_3ds_macro,
    _eval_ext_datasets,
    benchmark_latency_1024,
    calibrate_grid_fast,
    evaluate_loader,
    evaluate_tta4_r1_nogate,
)
from light_correction.train_roofpeel import _apply_random_whole_roof_erasure, _warm_start_matching_weights
from legacy import (
    PROJECT_ROOT,
    atomic_checkpoint,
    configure_runtime,
    seed_everything,
    write_json,
)
from data import corrupt_input as corrupt_severe_fn
from guard_runtime import prepare_partition


class _UniformPatchWrapper(Dataset):
    """当高分辨率微调（如 768x768）遇到较小原生裁片（如 WHU 512x512）时，统一双线性/最近邻对齐到目标尺寸。"""

    def __init__(self, base: Dataset, target_size: int):
        self.base = base
        self.target_size = int(target_size)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        it = self.base[idx]
        h, w = it['rgb'].shape[-2:]
        s = self.target_size
        if h == s and w == s:
            return it
        out = dict(it)
        out['rgb'] = F.interpolate(it['rgb'][None], size=(s, s), mode='bilinear', align_corners=False)[0]
        for k in ('initial', 'reference', 'valid'):
            if k in it:
                out[k] = (F.interpolate(it[k][None].float(), size=(s, s), mode='nearest')[0] >= 0.5).float()
        for k in ('gt_instances', 'prior_inst_ids'):
            if k in it:
                out[k] = F.interpolate(it[k][None, None].float(), size=(s, s), mode='nearest')[0, 0].to(torch.int32)
        if 'center_target' in it:
            out['center_target'] = F.interpolate(it['center_target'][None], size=(s, s), mode='bilinear', align_corners=False)[0]
        s4 = s // 4
        if 'offset_s4' in it:
            out['offset_s4'] = F.interpolate(it['offset_s4'][None], size=(s4, s4), mode='bilinear', align_corners=False)[0] * (float(s) / float(max(h, 1)))
        if 'facade_s4' in it:
            out['facade_s4'] = (F.interpolate(it['facade_s4'][None], size=(s4, s4), mode='nearest')[0] >= 0.5).float()
        if 'teacher_s4' in it:
            out['teacher_s4'] = F.interpolate(it['teacher_s4'][None], size=(s4, s4), mode='bilinear', align_corners=False)[0]
        if 'shift_target_s4' in it:
            out['shift_target_s4'] = F.interpolate(it['shift_target_s4'][None], size=(s4, s4), mode='nearest')[0] * (float(s) / float(max(h, 1)))
        for sk in ('shift_active_s4', 'shift_weight_s4'):
            if sk in it:
                out[sk] = F.interpolate(it[sk][None], size=(s4, s4), mode='nearest')[0]
        return out


def _apply_multiscale_zoom_batch(
    rgb: torch.Tensor,
    initial: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    gt_inst: torch.Tensor | None,
    prior_iids: torch.Tensor | None,
    scale_min: float = 0.78,
    scale_max: float = 1.22,
    prob: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """零参数多尺度缩放增强：随机在 [0.78x, 1.22x] 内缩放裁切回原分辨率，专治 512->1024 状态空间尺度退化。"""
    if prob <= 0.0 or float(torch.rand(1).item()) >= prob:
        return rgb, initial, reference, valid, gt_inst, prior_iids
    bsz, _, h, w = rgb.shape
    scale = float(torch.empty(1).uniform_(scale_min, scale_max).item())
    if abs(scale - 1.0) < 0.04:
        return rgb, initial, reference, valid, gt_inst, prior_iids

    nh = max(64, int(round(h * scale / 16.0)) * 16)
    nw = max(64, int(round(w * scale / 16.0)) * 16)

    def _resize_crop(x: torch.Tensor, is_mask: bool, is_int: bool = False) -> torch.Tensor:
        mode = 'nearest' if (is_mask or is_int) else 'bilinear'
        kw = {} if mode == 'nearest' else {'align_corners': False}
        y = F.interpolate(x.float(), size=(nh, nw), mode=mode, **kw)
        if nh >= h and nw >= w:
            y0 = int(torch.randint(0, nh - h + 1, (1,)).item())
            x0 = int(torch.randint(0, nw - w + 1, (1,)).item())
            y = y[..., y0 : y0 + h, x0 : x0 + w]
        else:
            pad_b = max(0, h - nh)
            pad_r = max(0, w - nw)
            y = F.pad(y, (0, pad_r, 0, pad_b), mode='constant', value=0.0)[..., :h, :w]
        if is_int:
            return y.to(torch.int32)
        if is_mask:
            return (y >= 0.5).to(x.dtype)
        return y.to(x.dtype)

    rgb_o = _resize_crop(rgb, is_mask=False)
    ini_o = _resize_crop(initial, is_mask=True)
    ref_o = _resize_crop(reference, is_mask=True)
    val_o = _resize_crop(valid, is_mask=True)
    gt_o = _resize_crop(gt_inst.unsqueeze(1), is_mask=False, is_int=True).squeeze(1) if gt_inst is not None else None
    pid_o = _resize_crop(prior_iids.unsqueeze(1), is_mask=False, is_int=True).squeeze(1) if prior_iids is not None else None
    return rgb_o, ini_o, ref_o, val_o, gt_o, pid_o


def _synthesize_r2_micro_residual(reference: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """M5 (P7) 异构 R2 残余精修课程：在真值附近构造 2-5px 微平移或细边毛刺，逼出第 2 轮真精修能力。"""
    bsz, _, h, w = reference.shape
    out = reference.float().clone()
    for b in range(bsz):
        u = float(torch.rand(1).item())
        if u < 0.30:
            # 30% 保持完好，防止 R2 破坏干净结果
            continue
        elif u < 0.70:
            # 40% 构造 2-5px 残余微平移
            dx = int(torch.randint(2, 6, (1,)).item()) * (1 if float(torch.rand(1).item()) < 0.5 else -1)
            dy = int(torch.randint(2, 6, (1,)).item()) * (1 if float(torch.rand(1).item()) < 0.5 else -1)
            shifted = torch.roll(out[b : b + 1], shifts=(dy, dx), dims=(-2, -1))
            out[b : b + 1] = shifted
        else:
            # 30% 构造 3px 膨胀毛刺或腐蚀缺边
            if float(torch.rand(1).item()) < 0.5:
                out[b : b + 1] = F.max_pool2d(out[b : b + 1], kernel_size=5, stride=1, padding=2)
            else:
                out[b : b + 1] = 1.0 - F.max_pool2d(1.0 - out[b : b + 1], kernel_size=5, stride=1, padding=2)
    return (out * (valid > 0.5).float()).to(reference.dtype)


def _build_purelite_model(config: dict, pretrained_file: str | None) -> PureLiteV2Corrector:
    mcfg = dict(config['model'])
    return PureLiteV2Corrector(
        backbone_mode=mcfg.get('backbone_mode', 'lite'),
        lite_depths=tuple(mcfg.get('lite_depths', [2, 2, 4, 2])),
        lite_mlp_ratio=float(mcfg.get('lite_mlp_ratio', 2.0)),
        neck_dim=int(mcfg.get('neck_dim', 64)),
        pretrained_file=pretrained_file,
        use_peeler=bool(mcfg.get('use_peeler', True)),
        use_pure_prompt=bool(mcfg.get('use_pure_prompt', True)),
        use_phys3d_aux=bool(mcfg.get('use_phys3d_aux', True)),
        use_blank_recovery=bool(mcfg.get('use_blank_recovery', False)),
        use_sparse_box_sdf=bool(mcfg.get('use_sparse_box_sdf', False)),
        use_dual_fft_shift=bool(mcfg.get('use_dual_fft_shift', False)),
        use_style_film=bool(mcfg.get('use_style_film', False)),
        use_action_obj_gate=bool(mcfg.get('use_action_obj_gate', False)),
        use_hetero_r2=bool(mcfg.get('use_hetero_r2', False)),
        sparse_disagree_thresh=float(mcfg.get('sparse_disagree_thresh', 0.08)),
        max_train_rois=int(mcfg.get('max_train_rois', 16)),
        max_eval_rois=int(mcfg.get('max_eval_rois', 40)),
        max_blank_objs=int(mcfg.get('max_blank_objs', 8)),
        logit_scale=float(mcfg.get('logit_scale', 8.0)),
        detach_accept_inputs=bool(mcfg.get('detach_accept_inputs', True)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='PureLite-V2 (P1-P7) Pure Lightweight 3-Dataset Trainer')
    parser.add_argument('--stage', choices=['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7'], required=True)
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pretrained-file', default=None)
    parser.add_argument('--init-from', default=None)
    parser.add_argument('--multi-data-manifest', default=None)
    parser.add_argument('--phys3d-dir', default=None)
    parser.add_argument('--functional-test', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    work_root = configure_runtime(args.work_root)
    seed_everything(int(config['seed']))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    patch_sz = 256 if args.functional_test else int(config['patch_size'])
    settings = {
        'patch_size': patch_sz,
        'rounds': int(config['rounds']),
        'batch_per_gpu': 1 if args.functional_test else int(config['batch_per_gpu']),
        'gradient_accumulation': 1 if args.functional_test else int(config['gradient_accumulation']),
        'workers_per_gpu': 0 if args.functional_test else int(config.get('workers_per_gpu', 2)),
        'precision': config['precision'],
        'train_crops_per_image': 1 if args.functional_test else int(config['train_crops_per_image']),
        'validation_crops_per_image': 1,
        'seed': int(config['seed']),
        'validation_seed': int(config['seed']) + 777,
        'calibration_fraction': 0.5,
        'calibration_seed': 20261104,
        'release_current_below': 0.5,
        'release_candidate_threshold': 0.85,
    }
    _, partition = prepare_partition(args.cache, settings, functional_only=args.functional_test, verify=False)
    run_dir = work_root / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / 'config_used.json', config)
    write_json(run_dir / 'partition.json', partition)

    multi_manifest = (
        json.loads(Path(args.multi_data_manifest).read_text(encoding='utf-8'))
        if args.multi_data_manifest and Path(args.multi_data_manifest).exists()
        else None
    )

    model = _build_purelite_model(config, args.pretrained_file).to(device)
    if args.init_from and Path(args.init_from).exists() and not args.eval_only:
        ws = _warm_start_matching_weights(model, args.init_from)
        print(f'>>> [PureLite-{args.stage.upper()}] Warm-started from {args.init_from}: {ws}', flush=True)

    loss_fn = GLLightCorrectionLoss(**config['loss_weights']).to(device)
    pl_w = config.get('purelite_loss_weights', {})
    w_peel = float(pl_w.get('peel_weight', 0.35))
    w_blank = float(pl_w.get('blank_recovery_weight', 0.30))
    w_roi_sdf = float(pl_w.get('roi_box_sdf_weight', 0.55))
    w_phys_off = float(pl_w.get('phys_offset_weight', 0.15))
    w_phys_fac = float(pl_w.get('phys_facade_weight', 0.25))
    w_global_shift = float(pl_w.get('global_shift_weight', 0.30))
    w_inst_lock = float(pl_w.get('inst_lock_weight', 0.35))
    w_r2_curr = float(pl_w.get('r2_curriculum_weight', 0.35))
    erase_prob = float(pl_w.get('random_whole_erase_prob', 0.50))
    ms_zoom_prob = float(config.get('multiscale_zoom_prob', 0.0))

    use_phys = bool(config['model'].get('use_phys3d_aux', True))

    calib_val_settings = dict(settings)
    calib_val_settings['patch_size'] = 256 if args.functional_test else 512
    calib_val_settings['batch_per_gpu'] = 1 if args.functional_test else int(config.get('eval_batch_512', 6))
    calib_512_loader = _build_bonai_val_loader(
        args.cache, calib_val_settings, partition['calibration_groups'], config['excluded_groups'], 'mild85'
    )
    if args.functional_test:
        calib_512_loader.dataset.indices = calib_512_loader.dataset.indices[:5]

    def _run_stage(stage_name: str, epochs: int, lr: float, eval_use_gate: bool) -> Path:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=float(config['weight_decay']))
        est_n = (
            2
            if args.functional_test
            else (8024 if (multi_manifest is not None and (multi_manifest.get('whu_train') or multi_manifest.get('inria_train'))) else 4824)
        )
        steps_per_ep = max(1, est_n // (settings['batch_per_gpu'] * settings['gradient_accumulation']))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)
        amp_ctx = (
            torch.amp.autocast('cuda', dtype=torch.bfloat16)
            if device.type == 'cuda' and config['precision'] == 'bfloat16'
            else nullcontext()
        )
        patience = int(config.get('early_stop_patience', 5))
        min_epochs = int(config.get('early_stop_min_epochs', 10)) if (stage_name == 'stage1_proposal' and not args.functional_test) else 0
        corr_w = float(config.get('early_stop_corrupted_weight', 0.75))
        clean_floor = float(config.get('early_stop_clean_floor', 0.975))
        best_score = -1.0
        no_improve = 0
        best_path = run_dir / f'best_{stage_name}.pt'
        hist_path = run_dir / 'history.jsonl'
        need_inst = (stage_name == 'stage1_proposal') and (model.use_blank_recovery or model.use_sparse_box_sdf)
        need_shift = (stage_name == 'stage1_proposal') and model.use_dual_fft_shift

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            ext_parts = []
            if multi_manifest is not None and (multi_manifest.get('whu_train') or multi_manifest.get('inria_train')):
                whu_cap = 2 if args.functional_test else int(config.get('whu_train_per_epoch', 1600))
                inria_cap = 2 if args.functional_test else int(config.get('inria_train_per_epoch', 1600))
                clean_r = float(config.get('mild85_train_clean_ratio', 0.25))
                if multi_manifest.get('whu_train'):
                    w_ds = ImageMaskRoofEpisodes(
                        items=multi_manifest['whu_train'],
                        corrupt_severe_fn=corrupt_severe_fn,
                        seed=int(config['seed']) + 101,
                        epoch=epoch - 1,
                        training=True,
                        severity='mild85',
                        clean_ratio=clean_r,
                        mild_ratio=1.0 - clean_r,
                        return_phys_dummy=use_phys,
                        return_instances=need_inst,
                        return_shift_target=need_shift,
                        patch_size=patch_sz,
                        max_samples_per_epoch=whu_cap,
                    )
                    ext_parts.append(_UniformPatchWrapper(w_ds, patch_sz))
                if multi_manifest.get('inria_train'):
                    i_ds = ImageMaskRoofEpisodes(
                        items=multi_manifest['inria_train'],
                        corrupt_severe_fn=corrupt_severe_fn,
                        seed=int(config['seed']) + 202,
                        epoch=epoch - 1,
                        training=True,
                        severity='mild85',
                        clean_ratio=clean_r,
                        mild_ratio=1.0 - clean_r,
                        return_phys_dummy=use_phys,
                        return_instances=need_inst,
                        return_shift_target=need_shift,
                        patch_size=patch_sz,
                        max_samples_per_epoch=inria_cap,
                    )
                    ext_parts.append(_UniformPatchWrapper(i_ds, patch_sz))

            if use_phys:
                bonai_ds = Phys3DAndTeacherBONAIDataset(
                    cache=args.cache,
                    project_root=PROJECT_ROOT,
                    settings=settings,
                    excluded_groups=config['excluded_groups'],
                    phys3d_dir=args.phys3d_dir,
                    teacher_dir=None,  # 严格零教师模型
                    clean_every=int(config.get('clean_every', 4)),
                    epoch=epoch - 1,
                    functional_test=args.functional_test,
                    return_instances=need_inst,
                    return_shift_target=need_shift,
                )
            else:
                bonai_ds = DualTierRoofEpisodes(
                    cache=args.cache,
                    project_root=PROJECT_ROOT,
                    split='train',
                    settings=settings,
                    corrupt_severe_fn=corrupt_severe_fn,
                    training=True,
                    include_clean=False,
                    clean_every=int(config.get('clean_every', 4)),
                    severity='mild85',
                    excluded_groups=config['excluded_groups'],
                    epoch=epoch - 1,
                    return_instances=need_inst,
                    return_shift_target=need_shift,
                )
                if args.functional_test:
                    bonai_ds.indices = bonai_ds.indices[:2]

            ds = ConcatDataset([bonai_ds, *ext_parts]) if ext_parts else bonai_ds
            loader = DataLoader(
                ds,
                batch_size=settings['batch_per_gpu'],
                shuffle=True,
                num_workers=0 if args.functional_test else min(2, settings['workers_per_gpu']),
                collate_fn=_collate_branch,
                pin_memory=torch.cuda.is_available(),
                multiprocessing_context='spawn' if (not args.functional_test and settings['workers_per_gpu'] > 0) else None,
            )

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            n_batches = 0
            cur_accum = int(settings['gradient_accumulation'])

            for step_idx, batch in enumerate(loader, start=1):
                rgb = torch.as_tensor(batch['rgb']).to(device, non_blocking=True)
                initial = torch.as_tensor(batch['initial']).to(device, non_blocking=True)
                reference = torch.as_tensor(batch['reference']).to(device, non_blocking=True)
                valid = torch.as_tensor(batch['valid']).to(device, non_blocking=True)
                gt_inst = torch.as_tensor(batch['gt_instances']).to(device, non_blocking=True) if 'gt_instances' in batch else None
                prior_iids = torch.as_tensor(batch['prior_inst_ids']).to(device, non_blocking=True) if 'prior_inst_ids' in batch else None

                # P2/P3/P4: 全图整栋随机抹除自监督增强（仅非 clean 样本）
                if stage_name == 'stage1_proposal' and model.use_blank_recovery and prior_iids is not None:
                    initial, prior_iids = _apply_random_whole_roof_erasure(initial, prior_iids, batch['mode'], prob=erase_prob, max_drop=2)

                # P4: 多尺度缩放增强（0.78x-1.22x，专治 512->1024 状态空间尺度退化）
                zoomed = False
                if stage_name == 'stage1_proposal' and ms_zoom_prob > 0.0:
                    prev_rgb = rgb
                    rgb, initial, reference, valid, gt_inst, prior_iids = _apply_multiscale_zoom_batch(
                        rgb, initial, reference, valid, gt_inst, prior_iids, prob=ms_zoom_prob
                    )
                    zoomed = rgb is not prev_rgb

                with amp_ctx:
                    use_gate_rollout = (stage_name == 'stage2_accept') and (step_idx % 2 == 0)
                    res = model(
                        rgb,
                        initial,
                        run_rollout=True,
                        rounds=int(config['rounds']),
                        use_accept_gate=use_gate_rollout,
                        accept_rule=config['default_accept_rule'],
                        early_stop_tol=0.0,
                        detach_between_rounds=True,
                    )
                    lstage = 'accept_only' if stage_name == 'stage2_accept' else 'joint'
                    loss, _ = loss_fn(res, reference, valid, stage=lstage)

                    if stage_name == 'stage1_proposal':
                        st0 = res['steps'][0]
                        if 'easy_logits_s4' in st0 and 'hard_logits_s4' in st0:
                            loss = loss + w_peel * two_layer_peel_loss(
                                st0['easy_logits_s4'], st0['hard_logits_s4'], reference, valid
                            )
                        if 'blank_out' in st0:
                            loss = loss + w_blank * blank_recovery_loss(
                                st0['blank_out'], initial, reference, valid, gt_instances=gt_inst
                            )
                        if 'roi_records' in st0 and gt_inst is not None:
                            loss = loss + w_roi_sdf * compute_roi_box_sdf_loss(
                                roi_records=st0['roi_records'],
                                gt_instances=gt_inst,
                                prior_inst_ids=prior_iids,
                                reference=reference,
                                out_hw=tuple(reference.shape[-2:]),
                                use_tight_sdf=True,
                            )
                        # M1 (P5+): 整图级 2D FFT 公共刚性平移门控与位移监督
                        if (not zoomed) and 'global_shift_out' in st0 and 'shift_target_s4' in batch:
                            st_gt = torch.as_tensor(batch['shift_target_s4']).to(device, non_blocking=True)
                            sa_gt = torch.as_tensor(batch['shift_active_s4']).to(device, non_blocking=True)
                            sw_gt = torch.as_tensor(batch['shift_weight_s4']).to(device, non_blocking=True)
                            loss = loss + w_global_shift * global_fft_shift_loss(st0['global_shift_out'], st_gt, sa_gt, sw_gt)
                        # M2 (P6+): 实例级完好建筑零误伤门控监督
                        if 'inst_lock_out' in st0:
                            loss = loss + w_inst_lock * instance_clean_lock_loss(st0['inst_lock_out'], initial, reference, valid)
                        # M5 (P7): 异构 R2 残余微移/缺角精修课程（让第 2 轮真正学会二次精修！）
                        if model.use_hetero_r2 and (step_idx % 2 == 0):
                            mid_state = _synthesize_r2_micro_residual(reference, valid)
                            fake_hist = (mid_state - initial).clamp(-1.0, 1.0)
                            # 避免全 0 历史导致 R2 门控未激活
                            if float(fake_hist.abs().max().item()) < 1e-4:
                                fake_hist = fake_hist + 1e-3
                            cache_r2 = model.encode_rgb(rgb)
                            out_r2 = model.step_with_cached_rgb(cache_r2, mid_state, fake_hist)
                            loss_r2 = proposal_correction_loss(
                                current=mid_state,
                                candidate=out_r2['candidate'],
                                candidate_logit=out_r2['candidate_logit'],
                                reference=reference,
                                valid=valid,
                                error_focus_weight=3.0,
                                clean_preserve_weight=0.5,
                            )
                            loss = loss + w_r2_curr * loss_r2
                        # 纯公开 BONAI 3D 几何多边形辅助监督（非缩放批精确像素对齐，零教师模型）
                        if use_phys and (not zoomed) and 'phys_offset_s4' in st0 and 'offset_s4' in batch:
                            off_t = torch.as_tensor(batch['offset_s4']).to(device, non_blocking=True)
                            fac_t = torch.as_tensor(batch['facade_s4']).to(device, non_blocking=True)
                            has_p = torch.as_tensor(batch['has_phys']).to(device, non_blocking=True).view(-1, 1, 1, 1)
                            ref_s4 = (F.avg_pool2d(reference.float(), 4, 4) >= 0.5).float() * has_p
                            if ref_s4.sum() > 1.0:
                                pred_off = st0['phys_offset_s4'].float()
                                if pred_off.shape[-2:] != off_t.shape[-2:]:
                                    pred_off = F.interpolate(pred_off, size=off_t.shape[-2:], mode='bilinear', align_corners=False)
                                loss = loss + w_phys_off * (
                                    (F.smooth_l1_loss(pred_off / 16.0, off_t.float() / 16.0, beta=0.2, reduction='none') * ref_s4).sum()
                                    / (ref_s4.sum() * 2.0).clamp_min(1.0)
                                )
                            if has_p.sum() > 0.5:
                                pred_fac = st0['phys_facade_s4'].float()
                                if pred_fac.shape[-2:] != fac_t.shape[-2:]:
                                    pred_fac = F.interpolate(pred_fac, size=fac_t.shape[-2:], mode='bilinear', align_corners=False)
                                val_s4 = (F.avg_pool2d(valid.float(), 4, 4) > 0.5).float() * has_p
                                fac_w = (1.0 + 3.0 * fac_t.float()) * val_s4
                                loss = loss + w_phys_fac * (
                                    (F.binary_cross_entropy_with_logits(pred_fac, fac_t.float(), reduction='none') * fac_w).sum()
                                    / fac_w.sum().clamp_min(1.0)
                                )

                    loss_scaled = loss / cur_accum

                loss_scaled.backward()
                loss_acc += float(loss.detach().item())
                n_batches += 1
                if step_idx % cur_accum == 0 or step_idx == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, float(config['gradient_clip']))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            val_res = evaluate_loader(
                model,
                calib_512_loader,
                device,
                rounds=int(config['max_rounds_eval']),
                use_accept_gate=eval_use_gate,
                rule=config['default_accept_rule'],
                precision=config['precision'],
            )
            elapsed = time.time() - t0
            corr_v = float(val_res['final_corrupted_macro_iou'])
            clean_v = float(val_res['clean_iou'])
            score = corr_w * corr_v + (1.0 - corr_w) * clean_v
            if clean_floor > 0.0 and clean_v < clean_floor:
                score -= (clean_floor - clean_v) * 2.0
            rec = {
                'stage': stage_name,
                'epoch': epoch,
                'n_samples': len(ds),
                'patch_size': patch_sz,
                'train_loss': round(loss_acc / max(n_batches, 1), 5),
                'corrupted_iou': corr_v,
                'clean_iou': clean_v,
                'rgb_only_iou': val_res['rgb_only_iou'],
                'selection_score': round(score, 6),
                'elapsed_sec': round(elapsed, 2),
            }
            with hist_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            print(
                f'[purelite_{args.stage} {stage_name} {epoch}/{epochs}] n={len(ds)} sz={patch_sz} loss={rec["train_loss"]:.4f} '
                f'corrupted={corr_v:.4f} clean={clean_v:.4f} rgb={rec["rgb_only_iou"]:.4f} '
                f'score={score:.4f} ({elapsed:.1f}s)',
                flush=True,
            )
            if score > best_score + 1e-4:
                best_score = score
                no_improve = 0
                payload = {'model': model.state_dict(), 'config': config, 'stage': args.stage, 'epoch': epoch, 'score': score}
                atomic_checkpoint(best_path, payload)
                atomic_checkpoint(run_dir / 'best.pt', payload)
            else:
                no_improve += 1
                if patience > 0 and epoch >= min_epochs and no_improve >= patience:
                    print(f'[purelite_{args.stage} {stage_name}] 连续 {no_improve} 轮未提升，触发早停。', flush=True)
                    break
        return best_path

    if not args.eval_only:
        model.unfreeze_all()
        best_s1 = _run_stage(
            'stage1_proposal',
            1 if args.functional_test else int(config.get('proposal_epochs', 24)),
            float(config['learning_rate']),
            False,
        )
        accept_ep = 1 if args.functional_test else int(config.get('accept_epochs', 6))
        if accept_ep > 0:
            if best_s1.exists():
                model.load_state_dict(torch.load(best_s1, map_location='cpu', weights_only=False)['model'], strict=True)
            model.freeze_for_accept_stage()
            _run_stage('stage2_accept', accept_ep, float(config.get('accept_learning_rate', config['learning_rate'])), True)
            model.unfreeze_all()

    best_ckpt = run_dir / 'best.pt'
    if best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location='cpu', weights_only=False)['model'], strict=True)

    # 原生生态多尺寸校准 + 独立审核（BONAI 1024 + WHU 512 + Inria 1024）
    eval_sz = 256 if args.functional_test else int(config['native_eval_size'])
    eval_bs = 1 if args.functional_test else int(config.get('eval_batch_512', 8) if eval_sz <= 512 else config.get('eval_batch_1024', 4))
    native_settings = dict(settings)
    native_settings.update(
        patch_size=eval_sz,
        batch_per_gpu=eval_bs,
        validation_crops_per_image=1,
    )
    calib_m85 = _build_bonai_val_loader(args.cache, native_settings, partition['calibration_groups'], config['excluded_groups'], 'mild85')
    audit_m85 = _build_bonai_val_loader(args.cache, native_settings, partition['audit_groups'], config['excluded_groups'], 'mild85')
    if args.functional_test:
        calib_m85.dataset.indices = calib_m85.dataset.indices[:5]
        audit_m85.dataset.indices = audit_m85.dataset.indices[:5]

    eval_rounds = int(config['max_rounds_eval'])
    clean_min_calib = float(config.get('clean_min_calib', 0.983))
    calib_rules = _build_calibration_grid(config)

    calib_nogate = evaluate_loader(model, calib_m85, device, eval_rounds, False, config['default_accept_rule'], config['precision'])
    best_rule, best_calib, clean_pass = calibrate_grid_fast(
        model, calib_m85, device, eval_rounds, calib_rules, config['precision'], clean_min_calib=clean_min_calib
    )
    audit_nogate = evaluate_loader(model, audit_m85, device, eval_rounds, False, best_rule, config['precision'])
    audit_gated = evaluate_loader(model, audit_m85, device, eval_rounds, True, best_rule, config['precision'])
    audit_tta4 = evaluate_tta4_r1_nogate(model, audit_m85, device, config['precision'])
    oracle_curve = evaluate_with_oracle_curve(model, audit_m85, device, eval_rounds, best_rule, config['precision'])
    ext_res = _eval_ext_datasets(model, multi_manifest, device, config, best_rule, args.functional_test, severities=('mild85',))
    latency = benchmark_latency_1024(
        model, device, config['precision'], warmup=3 if args.functional_test else 15, iters=5 if args.functional_test else 40
    )

    total_params = sum(p.numel() for p in model.parameters())
    infer_params = sum(
        p.numel() for n, p in model.named_parameters() if not n.startswith(('phys_offset_head.', 'phys_facade_head.'))
    )
    report = {
        'run_name': args.run_name,
        'branch': f'purelite_{args.stage}',
        'eval_resolution': int(config['native_eval_size']),
        'input_mode': 'mild85',
        'clean_min_calib': clean_min_calib,
        'total_parameters': infer_params,
        'train_parameters': total_params,
        'latency_1024_bf16': latency,
        'clean_threshold_met_on_calib': clean_pass,
        'selected_rule': best_rule,
        'calibrate_1024_mild85_nogate': calib_nogate,
        'calibrate_1024_mild85_gated': best_calib,
        'audit_1024_mild85_nogate': audit_nogate,
        'audit_1024_mild85_gated': audit_gated,
        'audit_1024_mild85_r1_nogate_tta4': audit_tta4,
        'oracle_99_delivery_curve': oracle_curve,
        **ext_res,
    }
    macro_3ds = _compute_3ds_macro(report)
    if macro_3ds is not None:
        report['summary_3datasets'] = macro_3ds
    write_json(run_dir / 'final_report.json', report)
    print(
        f'=== PureLite-{args.stage.upper()} 3DS Audit ===',
        json.dumps(
            {
                'run_name': args.run_name,
                'params_m': round(infer_params / 1e6, 2),
                'bonai_init': round(audit_gated['initial_corrupted_macro_iou'] * 100, 2),
                'bonai_gated': round(audit_gated['final_corrupted_macro_iou'] * 100, 2),
                'bonai_tta': round(audit_tta4['final_corrupted_macro_iou'] * 100, 2),
                'bonai_clean': round(audit_gated['clean_iou'] * 100, 2),
                'bonai_rgb': round(audit_gated['rgb_only_iou'] * 100, 2),
                '3ds_gated': round((macro_3ds or {}).get('mild85_gated_macro_iou', 0.0) * 100, 2),
                'r1_ms': latency.get('round1_median_ms'),
                'oracle_99': oracle_curve.get('min_review_pct_for_target_iou'),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
