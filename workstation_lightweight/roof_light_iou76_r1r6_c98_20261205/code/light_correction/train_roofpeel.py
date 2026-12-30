"""RoofPeel-BoxSDF (X1 -> X2 -> X3 -> X4) 三数据集联合训练、校准、审核与 99% 交付曲线统一入口。

严格遵守项目约定：
- 严格单卡 GPU 1 (CUDA_VISIBLE_DEVICES=1)；
- 三数据集联合训练（BONAI 4824 + WHU 1600/ep + Inria 1600/ep = 8024 样本/轮，输入交并比 ~76-78%）；
- clean 校准门槛 0.983（确保独立审核 clean >= 98.0%）；
- 全部验证/校准/审核 DataLoader workers=0，杜绝 CUDA fork 死锁；
- 100% 无参考推理（gt_instances / prior_inst_ids / phys3d / teacher 仅用于训练损失，推理零依赖）。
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
from torch.utils.data import ConcatDataset, DataLoader

CODE_DIR = Path(__file__).resolve().parents[1]
for extra in (CODE_DIR, CODE_DIR / 'region_guard', CODE_DIR / 'iterative_correction'):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from light_correction.losses import GLLightCorrectionLoss
from light_correction.mild_corrupt import DualTierRoofEpisodes
from light_correction.multi_dataset import ImageMaskRoofEpisodes
from light_correction.roofpeel_boxsdf import (
    RoofPeelBoxSDFCorrector,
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
    _make_loader,
    benchmark_latency_1024,
    calibrate_grid_fast,
    evaluate_loader,
    evaluate_tta4_r1_nogate,
)
from legacy import (
    PROJECT_ROOT,
    atomic_checkpoint,
    configure_runtime,
    seed_everything,
    write_json,
)
from data import corrupt_input as corrupt_severe_fn
from guard_runtime import prepare_partition


def _apply_random_whole_roof_erasure(
    initial: torch.Tensor,
    prior_inst_ids: torch.Tensor | None,
    modes: list[str],
    prob: float = 0.5,
    max_drop: int = 2,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """训练期整栋级自监督漏标增强：对非 clean 样本随机抹除 1~2 栋已有屋顶，保留原 RGB 强制找回。"""
    if prior_inst_ids is None or prob <= 0.0:
        return initial, prior_inst_ids
    init_out = initial.clone()
    pid_out = prior_inst_ids.clone()
    bsz = initial.shape[0]
    for b in range(bsz):
        if modes[b] == 'clean':
            continue
        if float(torch.rand(1).item()) >= prob:
            continue
        ids = torch.unique(pid_out[b])
        ids = ids[ids > 0]
        if ids.numel() < 3:
            continue
        k = min(max_drop, int(torch.randint(1, max_drop + 1, (1,)).item()), int(ids.numel()) - 1)
        perm = torch.randperm(ids.numel(), device=ids.device)[:k]
        drop_ids = ids[perm]
        for did in drop_ids:
            m = pid_out[b] == did
            init_out[b, 0][m] = 0.0
            pid_out[b][m] = 0
    return init_out, pid_out


def _warm_start_matching_weights(model: torch.nn.Module, ckpt_path: str | Path) -> dict[str, int]:
    """安全热启动：仅加载名称与形状完全一致的参数（新增模块/扩展通道层自动保留初始化）。"""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    cur = model.state_dict()
    loaded = 0
    skipped = 0
    to_load = {}
    for k, v in state.items():
        if k in cur and cur[k].shape == v.shape:
            to_load[k] = v
            loaded += 1
        else:
            skipped += 1
    model.load_state_dict(to_load, strict=False)
    return {'loaded': loaded, 'skipped': skipped, 'total_target': len(cur)}


def _build_roofpeel_model(config: dict, pretrained_file: str | None) -> RoofPeelBoxSDFCorrector:
    mcfg = dict(config['model'])
    return RoofPeelBoxSDFCorrector(
        backbone_mode=mcfg.get('backbone_mode', 'lite'),
        lite_depths=tuple(mcfg.get('lite_depths', [2, 2, 4, 2])),
        lite_mlp_ratio=float(mcfg.get('lite_mlp_ratio', 2.0)),
        neck_dim=int(mcfg.get('neck_dim', 64)),
        pretrained_file=pretrained_file,
        use_peeler=bool(mcfg.get('use_peeler', True)),
        use_blank_recovery=bool(mcfg.get('use_blank_recovery', True)),
        use_box25_phasecorr=bool(mcfg.get('use_box25_phasecorr', False)),
        use_tight_sdf=bool(mcfg.get('use_tight_sdf', False)),
        use_phys3d_aux=bool(mcfg.get('use_phys3d_aux', False)),
        max_train_rois=int(mcfg.get('max_train_rois', 16)),
        max_eval_rois=int(mcfg.get('max_eval_rois', 40)),
        max_blank_objs=int(mcfg.get('max_blank_objs', 8)),
        logit_scale=float(mcfg.get('logit_scale', 8.0)),
        detach_accept_inputs=bool(mcfg.get('detach_accept_inputs', True)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='RoofPeel-BoxSDF (X1-X4) 3-Dataset Joint Trainer')
    parser.add_argument('--stage', choices=['x1', 'x2', 'x3', 'x4'], required=True)
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pretrained-file', default=None)
    parser.add_argument('--init-from', default=None, help='可选：从已有同底座检查点热启动匹配权重')
    parser.add_argument('--multi-data-manifest', default=None)
    parser.add_argument('--phys3d-dir', default=None)
    parser.add_argument('--teacher-dir', default=None)
    parser.add_argument('--functional-test', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    work_root = configure_runtime(args.work_root)
    seed_everything(int(config['seed']))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    settings = {
        'patch_size': 256 if args.functional_test else int(config['patch_size']),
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

    model = _build_roofpeel_model(config, args.pretrained_file).to(device)
    if args.init_from and Path(args.init_from).exists() and not args.eval_only:
        ws_rep = _warm_start_matching_weights(model, args.init_from)
        print(f'>>> [RoofPeel-{args.stage.upper()}] Warm-started from {args.init_from}: {ws_rep}', flush=True)

    loss_fn = GLLightCorrectionLoss(**config['loss_weights']).to(device)
    rp_weights = config.get('roofpeel_loss_weights', {})
    w_peel = float(rp_weights.get('peel_weight', 0.35))
    w_blank = float(rp_weights.get('blank_recovery_weight', 0.30))
    w_roi_sdf = float(rp_weights.get('roi_box_sdf_weight', 0.45))
    w_phys_off = float(rp_weights.get('phys_offset_weight', 0.15))
    w_phys_fac = float(rp_weights.get('phys_facade_weight', 0.25))
    w_teacher = float(rp_weights.get('teacher_kd_weight', 0.35))
    erase_prob = float(rp_weights.get('random_whole_erase_prob', 0.50))

    calib_512_settings = dict(settings)
    calib_512_settings['batch_per_gpu'] = 1 if args.functional_test else int(config.get('eval_batch_512', 8))
    calib_512_loader = _build_bonai_val_loader(
        args.cache, calib_512_settings, partition['calibration_groups'], config['excluded_groups'], 'mild85'
    )

    use_phys = args.stage == 'x4'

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
        need_inst = stage_name == 'stage1_proposal'

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            ext_parts = []
            if multi_manifest is not None and (multi_manifest.get('whu_train') or multi_manifest.get('inria_train')):
                whu_cap = 2 if args.functional_test else int(config.get('whu_train_per_epoch', 1600))
                inria_cap = 2 if args.functional_test else int(config.get('inria_train_per_epoch', 1600))
                clean_r = float(config.get('mild85_train_clean_ratio', 0.25))
                if multi_manifest.get('whu_train'):
                    ext_parts.append(
                        ImageMaskRoofEpisodes(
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
                            patch_size=int(settings['patch_size']),
                            max_samples_per_epoch=whu_cap,
                        )
                    )
                if multi_manifest.get('inria_train'):
                    ext_parts.append(
                        ImageMaskRoofEpisodes(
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
                            patch_size=int(settings['patch_size']),
                            max_samples_per_epoch=inria_cap,
                        )
                    )

            if use_phys:
                bonai_ds = Phys3DAndTeacherBONAIDataset(
                    cache=args.cache,
                    project_root=PROJECT_ROOT,
                    settings=settings,
                    excluded_groups=config['excluded_groups'],
                    phys3d_dir=args.phys3d_dir,
                    teacher_dir=args.teacher_dir,
                    clean_every=int(config.get('clean_every', 4)),
                    epoch=epoch - 1,
                    functional_test=args.functional_test,
                    return_instances=need_inst,
                )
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
                )
                if args.functional_test:
                    bonai_ds.indices = bonai_ds.indices[:2]
                ds = ConcatDataset([bonai_ds, *ext_parts]) if ext_parts else bonai_ds
                loader = _make_loader(ds, settings['batch_per_gpu'], 0 if args.functional_test else min(2, settings['workers_per_gpu']), shuffle=True)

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

                # 全图自监督整栋随机抹除（统一“修误剥”与“找漏标”任务，仅在 stage1 对非 clean 样本触发）
                if stage_name == 'stage1_proposal' and model.use_blank_recovery and prior_iids is not None:
                    initial, prior_iids = _apply_random_whole_roof_erasure(
                        initial, prior_iids, batch['mode'], prob=erase_prob, max_drop=2
                    )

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
                        # ① 两层背景剥离在线硬负例挖掘损失
                        if 'easy_logits_s4' in st0 and 'hard_logits_s4' in st0:
                            loss = loss + w_peel * two_layer_peel_loss(
                                st0['easy_logits_s4'], st0['hard_logits_s4'], reference, valid
                            )
                        # ② 全图空白区整栋找回损失
                        if 'blank_out' in st0:
                            loss = loss + w_blank * blank_recovery_loss(
                                st0['blank_out'], initial, reference, valid, gt_instances=gt_inst
                            )
                        # ③ 2.5x 外扩框单栋邻居消歧 + 1.25x 紧致框原分辨率截断 SDF 损失
                        if 'roi_records' in st0 and gt_inst is not None:
                            loss = loss + w_roi_sdf * compute_roi_box_sdf_loss(
                                roi_records=st0['roi_records'],
                                gt_instances=gt_inst,
                                prior_inst_ids=prior_iids,
                                reference=reference,
                                out_hw=tuple(reference.shape[-2:]),
                                use_tight_sdf=model.use_tight_sdf,
                            )
                        # ④ X4 物理 3D 偏移 + 纯立面负类 + 精度线 e6 软标签蒸馏
                        if use_phys:
                            if 'phys_offset_s4' in st0 and 'offset_s4' in batch:
                                off_t = torch.as_tensor(batch['offset_s4']).to(device, non_blocking=True)
                                fac_t = torch.as_tensor(batch['facade_s4']).to(device, non_blocking=True)
                                has_p = torch.as_tensor(batch['has_phys']).to(device, non_blocking=True).view(-1, 1, 1, 1)
                                ref_s4 = (F.avg_pool2d(reference.float(), 4, 4) >= 0.5).float() * has_p
                                if ref_s4.sum() > 1.0:
                                    pred_off = st0['phys_offset_s4'].float()
                                    if pred_off.shape[-2:] != off_t.shape[-2:]:
                                        pred_off = F.interpolate(pred_off, size=off_t.shape[-2:], mode='bilinear', align_corners=False)
                                    off_loss = (
                                        F.smooth_l1_loss(pred_off / 16.0, off_t.float() / 16.0, beta=0.2, reduction='none') * ref_s4
                                    ).sum() / (ref_s4.sum() * 2.0).clamp_min(1.0)
                                    loss = loss + w_phys_off * off_loss
                                if has_p.sum() > 0.5:
                                    pred_fac = st0['phys_facade_s4'].float()
                                    if pred_fac.shape[-2:] != fac_t.shape[-2:]:
                                        pred_fac = F.interpolate(pred_fac, size=fac_t.shape[-2:], mode='bilinear', align_corners=False)
                                    val_s4 = (F.avg_pool2d(valid.float(), 4, 4) > 0.5).float() * has_p
                                    fac_w = (1.0 + 3.0 * fac_t.float()) * val_s4
                                    fac_bce = F.binary_cross_entropy_with_logits(pred_fac, fac_t.float(), reduction='none')
                                    loss = loss + w_phys_fac * ((fac_bce * fac_w).sum() / fac_w.sum().clamp_min(1.0))
                            if 'teacher_s4' in batch:
                                tea_t = torch.as_tensor(batch['teacher_s4']).to(device, non_blocking=True)
                                has_tea = (tea_t >= 0.0).float()
                                if has_tea.sum() > 1.0:
                                    stu_rgb_s4 = F.avg_pool2d(res['rgb_roof_logits'].float(), 4, 4)
                                    if stu_rgb_s4.shape[-2:] != tea_t.shape[-2:]:
                                        stu_rgb_s4 = F.interpolate(stu_rgb_s4, size=tea_t.shape[-2:], mode='bilinear', align_corners=False)
                                    kd = F.binary_cross_entropy_with_logits(stu_rgb_s4, tea_t.clamp(0.0, 1.0), reduction='none')
                                    loss = loss + w_teacher * ((kd * has_tea).sum() / has_tea.sum().clamp_min(1.0))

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
                f'[roofpeel_{args.stage} {stage_name} {epoch}/{epochs}] n={len(ds)} loss={rec["train_loss"]:.4f} '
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
                    print(f'[roofpeel_{args.stage} {stage_name}] 连续 {no_improve} 轮未提升，触发早停。', flush=True)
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

    # 1024 校准 + 三数据集独立审核 + TTA4 + 99% 交付曲线 + 延迟评测
    native_settings = dict(settings)
    native_settings.update(
        patch_size=256 if args.functional_test else int(config['native_eval_size']),
        batch_per_gpu=1 if args.functional_test else int(config.get('eval_batch_1024', 4)),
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
        'branch': f'roofpeel_{args.stage}',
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
        f'=== RoofPeel-{args.stage.upper()} 3DS Audit ===',
        json.dumps(
            {
                'run_name': args.run_name,
                'params_m': round(infer_params / 1e6, 2),
                'bonai_gated': audit_gated['final_corrupted_macro_iou'],
                'bonai_clean': audit_gated['clean_iou'],
                '3ds_gated': (macro_3ds or {}).get('mild85_gated_macro_iou'),
                'r1_ms': latency.get('round1_median_ms'),
                'oracle_99': oracle_curve.get('min_review_pct_for_target_iou'),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
