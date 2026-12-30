"""统一屋顶标注纠错模型 v2 训练与评估入口（修复 DDP、支持两阶段解耦训练、多骨干与 1024 原图完整校准/审核）。"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

MODULE_DIR = Path(__file__).resolve().parent
CODE_DIR = MODULE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / 'region_guard') not in sys.path:
    sys.path.insert(0, str(CODE_DIR / 'region_guard'))

from unified_correction import UnifiedRoofCorrector, UnifiedCorrectionLoss, run_episode, DEFAULT_ACCEPT_RULE
import importlib.util, types
if importlib.util.find_spec('segmentation_models_pytorch') is None:
    sys.modules['segmentation_models_pytorch'] = types.ModuleType('segmentation_models_pytorch')
from legacy import (
    COUNT_KEYS,
    RoofEpisodes,
    configure_runtime,
    counts,
    make_loader,
    materialize_batch,
    seed_everything,
    summarize,
    atomic_checkpoint,
    write_json,
)
from guard_runtime import GeographicSubset, prepare_partition

CALIBRATION_GRID = [
    {'add_minimum': a, 'erase_minimum': e, 'margin': m}
    for a in (0.45, 0.60, 0.75)
    for e in (0.45, 0.60, 0.75)
    for m in (0.03, 0.08)
]


class CleanMixedEpisodes(torch.utils.data.Subset):
    """在训练集中按 clean_every 比例混入未人为改坏的原始屋顶标注，与旧版实验保持同口径。"""

    def __init__(self, cache: str, settings: dict, epoch: int, excluded_groups: list[str], clean_every: int):
        dataset = RoofEpisodes(cache, 'train', settings, epoch, True)
        excluded = set(excluded_groups)
        indices = [
            i for i in range(len(dataset))
            if dataset.records[i // dataset.repeats]['group'] not in excluded
        ]
        super().__init__(dataset, indices)
        self.epoch = epoch
        self.clean_every = clean_every

    def __getitem__(self, index: int):
        original = self.indices[index]
        item = self.dataset[original]
        if (original + self.epoch) % self.clean_every == 0:
            item['initial'] = item['reference'].clone()
            item['mode'] = 'clean'
        return item

    def __getitems__(self, indices):
        return [self[index] for index in indices]


def build_val_loader(cache: str, settings: dict, groups: list[str], excluded_groups: list[str]):
    dataset = RoofEpisodes(cache, 'validation', settings, training=False)
    wanted = set(groups) - set(excluded_groups)
    subset = GeographicSubset(dataset, wanted)
    if not len(subset):
        raise ValueError('排除指定地理组后验证集为空')
    return make_loader(subset, settings, False)


def _apply_multiscale_aug(
    rgb: torch.Tensor,
    initial: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    scale_min: float = 0.75,
    scale_max: float = 1.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """对整个 batch 做同步随机缩放并裁回/补零到原尺寸（补零区 valid=0，不污染监督）。"""
    _, _, h, w = rgb.shape
    scale = float(scale_min + (scale_max - scale_min) * torch.rand(()).item())
    if abs(scale - 1.0) < 0.03:
        return rgb, initial, reference, valid
    nh = max(32, int(round(h * scale / 16.0) * 16))
    nw = max(32, int(round(w * scale / 16.0) * 16))
    rgb_s = F.interpolate(rgb, size=(nh, nw), mode='bilinear', align_corners=False)
    init_s = F.interpolate(initial, size=(nh, nw), mode='nearest')
    ref_s = F.interpolate(reference, size=(nh, nw), mode='nearest')
    val_s = F.interpolate(valid, size=(nh, nw), mode='nearest')

    if nh >= h and nw >= w:
        top = int(torch.randint(0, nh - h + 1, ()).item())
        left = int(torch.randint(0, nw - w + 1, ()).item())
        return (
            rgb_s[:, :, top : top + h, left : left + w],
            init_s[:, :, top : top + h, left : left + w],
            ref_s[:, :, top : top + h, left : left + w],
            val_s[:, :, top : top + h, left : left + w],
        )
    # 缩小后随机居中/偏移贴回原尺寸画布，外圈 valid=0
    out_rgb = rgb.new_zeros((len(rgb), 3, h, w))
    out_init = initial.new_zeros((len(rgb), 1, h, w))
    out_ref = reference.new_zeros((len(rgb), 1, h, w))
    out_val = valid.new_zeros((len(rgb), 1, h, w))
    ch, cw = min(nh, h), min(nw, w)
    top = int(torch.randint(0, h - ch + 1, ()).item())
    left = int(torch.randint(0, w - cw + 1, ()).item())
    out_rgb[:, :, top : top + ch, left : left + cw] = rgb_s[:, :, :ch, :cw]
    out_init[:, :, top : top + ch, left : left + cw] = init_s[:, :, :ch, :cw]
    out_ref[:, :, top : top + ch, left : left + cw] = ref_s[:, :, :ch, :cw]
    out_val[:, :, top : top + ch, left : left + cw] = val_s[:, :, :ch, :cw]
    return out_rgb, out_init, out_ref, out_val


@torch.no_grad()
def evaluate_tta4_r1_nogate(
    model: UnifiedRoofCorrector,
    loader,
    device: torch.device,
    precision: str,
) -> dict:
    """内置 4 方向翻转 TTA（单轮裸提议），用于 1024 审核直接输出最优零训练增益。"""
    model.eval()
    transforms = (
        (lambda x: x, lambda x: x),
        (lambda x: torch.flip(x, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
        (lambda x: torch.flip(x, dims=[-2]), lambda x: torch.flip(x, dims=[-2])),
        (lambda x: torch.flip(x, dims=[-2, -1]), lambda x: torch.flip(x, dims=[-2, -1])),
    )
    totals: dict[str, dict[str, int]] = {}
    rgb_totals = _empty_counts()
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if device.type == 'cuda' and precision == 'bfloat16'
        else nullcontext()
    )
    for batch in loader:
        batch = materialize_batch(batch)
        rgb = batch['rgb'].to(device)
        initial = batch['initial'].to(device)
        init_np_b = (batch['initial'][:, 0].numpy() >= 0.5)
        ref_np_b = (batch['reference'][:, 0].numpy() >= 0.5)
        val_np_b = (batch['valid'][:, 0].numpy() > 0.5)
        modes = batch['mode']

        p_sum = rgb_sum = None
        for fwd, inv in transforms:
            with amp_ctx:
                res = run_episode(model, fwd(rgb), fwd(initial), rounds=1, use_accept_gate=False, early_stop_tol=0.0)
            p1 = inv(res['probability'].float())
            pr = inv(torch.sigmoid(res['rgb_roof_logits'].float()))
            p_sum = p1 if p_sum is None else (p_sum + p1)
            rgb_sum = pr if rgb_sum is None else (rgb_sum + pr)
        p_avg = (p_sum[:, 0].cpu().numpy() / 4.0) >= 0.5
        rgb_avg = (rgb_sum[:, 0].cpu().numpy() / 4.0) >= 0.5

        for i, mode in enumerate(modes):
            _add_counts(rgb_totals, counts(init_np_b[i], rgb_avg[i], ref_np_b[i], val_np_b[i]))
            slot = totals.setdefault(mode, _empty_counts())
            _add_counts(slot, counts(init_np_b[i], p_avg[i], ref_np_b[i], val_np_b[i]))

    by_mode = {}
    corr_iou, corr_bf1 = [], []
    tot_rep = tot_dmg = tot_chg = 0
    for mode, cf in sorted(totals.items()):
        sf = summarize(cf)
        ifn = float(sf['roof_iou'] or 0.0)
        bf1 = float(sf['boundary_f1_2px'] or 0.0)
        rep, dmg, chg = int(cf['repaired']), int(cf['damaged']), int(cf['changed'])
        by_mode[mode] = {
            'final_iou': round(ifn, 6),
            'boundary_f1_2px': round(bf1, 6),
            'repaired_pixels': rep,
            'damaged_pixels': dmg,
            'net_errors_removed': rep - dmg,
            'edit_precision': round(rep / chg, 6) if chg > 0 else 1.0,
        }
        if mode != 'clean':
            corr_iou.append(ifn)
            corr_bf1.append(bf1)
            tot_rep += rep
            tot_dmg += dmg
            tot_chg += chg
    return {
        'final_corrupted_macro_iou': round(sum(corr_iou) / len(corr_iou), 6) if corr_iou else 0.0,
        'final_corrupted_boundary_f1_2px': round(sum(corr_bf1) / len(corr_bf1), 6) if corr_bf1 else 0.0,
        'clean_iou': round(by_mode.get('clean', {}).get('final_iou', 0.0), 6),
        'rgb_only_iou': round(float(summarize(rgb_totals)['roof_iou'] or 0.0), 6),
        'corrupted_net_errors_removed': tot_rep - tot_dmg,
        'corrupted_edit_precision': round(tot_rep / tot_chg, 6) if tot_chg > 0 else 1.0,
        'by_mode': by_mode,
    }


def _empty_counts() -> dict[str, int]:
    return {k: 0 for k in COUNT_KEYS}


def _add_counts(acc: dict[str, int], item: dict[str, int]) -> None:
    for k in COUNT_KEYS:
        acc[k] += int(item[k])


@torch.no_grad()
def evaluate_loader(
    model: UnifiedRoofCorrector,
    loader,
    device: torch.device,
    rounds: int,
    use_accept_gate: bool,
    rule: dict[str, float],
    precision: str,
    fast_calib: bool = False,
) -> dict:
    model.eval()
    totals: dict[str, list[dict[str, int]]] = {}
    rgb_totals = _empty_counts()
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if device.type == 'cuda' and precision == 'bfloat16'
        else nullcontext()
    )
    for batch in loader:
        batch = materialize_batch(batch)
        rgb = batch['rgb'].to(device)
        initial = batch['initial'].to(device)
        reference = batch['reference']
        valid = batch['valid']
        modes = batch['mode']

        with amp_ctx:
            res = run_episode(
                model,
                rgb,
                initial,
                rounds=rounds,
                use_accept_gate=use_accept_gate,
                accept_rule=rule,
                early_stop_tol=0.0,
            )
        if fast_calib:
            # 校准网格快速模式：纯 GPU 统计 tp/fp/fn，跳过耗时的 CPU 1024 边界距离变换（提速 ~10x）
            fin_h = (res['probability'][:, 0] >= 0.5)
            ref_h = (reference[:, 0].to(device) >= 0.5)
            val_h = (valid[:, 0].to(device) > 0.5)
            for i, mode in enumerate(modes):
                v = val_h[i]
                p, r = fin_h[i], ref_h[i]
                slot = totals.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
                slot[2]['tp'] += int((p & r & v).sum().item())
                slot[2]['fp'] += int((p & ~r & v).sum().item())
                slot[2]['fn'] += int((~p & r & v).sum().item())
            continue
        init_np_b = (batch['initial'][:, 0].numpy() >= 0.5)
        r1_np_b = (res['states'][1][:, 0].detach().cpu().float().numpy() >= 0.5)
        fin_np_b = (res['probability'][:, 0].detach().cpu().float().numpy() >= 0.5)
        rgb_np_b = (torch.sigmoid(res['rgb_roof_logits'][:, 0].detach().cpu().float()).numpy() >= 0.5)
        ref_np_b = (reference[:, 0].numpy() >= 0.5)
        val_np_b = (valid[:, 0].numpy() > 0.5)

        for i, mode in enumerate(modes):
            c_init = counts(init_np_b[i], init_np_b[i], ref_np_b[i], val_np_b[i])
            c_r1 = counts(init_np_b[i], r1_np_b[i], ref_np_b[i], val_np_b[i])
            c_final = counts(init_np_b[i], fin_np_b[i], ref_np_b[i], val_np_b[i])
            c_rgb = counts(init_np_b[i], rgb_np_b[i], ref_np_b[i], val_np_b[i])
            _add_counts(rgb_totals, c_rgb)

            slot = totals.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
            _add_counts(slot[0], c_init)
            _add_counts(slot[1], c_r1)
            _add_counts(slot[2], c_final)

    by_mode = {}
    corrupted_final, corrupted_r1, corrupted_init, corrupted_bf1 = [], [], [], []
    tot_rep = tot_dmg = tot_chg = 0
    for mode, (c0, c1, cf) in sorted(totals.items()):
        s0, s1, sf = summarize(c0), summarize(c1), summarize(cf)
        i0 = float(s0['roof_iou'] or 0.0)
        i1 = float(s1['roof_iou'] or 0.0)
        ifn = float(sf['roof_iou'] or 0.0)
        bf1 = float(sf['boundary_f1_2px'] or 0.0)
        rep, dmg, chg = int(cf['repaired']), int(cf['damaged']), int(cf['changed'])
        by_mode[mode] = {
            'initial_iou': round(i0, 6),
            'round1_iou': round(i1, 6),
            'final_iou': round(ifn, 6),
            'boundary_f1_2px': round(bf1, 6),
            'repaired_pixels': rep,
            'damaged_pixels': dmg,
            'net_errors_removed': rep - dmg,
            'edit_precision': round(rep / chg, 6) if chg > 0 else 1.0,
        }
        if mode != 'clean':
            corrupted_init.append(i0)
            corrupted_r1.append(i1)
            corrupted_final.append(ifn)
            corrupted_bf1.append(bf1)
            tot_rep += rep
            tot_dmg += dmg
            tot_chg += chg

    clean_final = by_mode.get('clean', {}).get('final_iou', 0.0)
    corrupted_macro = sum(corrupted_final) / len(corrupted_final) if corrupted_final else 0.0
    corrupted_r1_macro = sum(corrupted_r1) / len(corrupted_r1) if corrupted_r1 else 0.0
    corrupted_init_macro = sum(corrupted_init) / len(corrupted_init) if corrupted_init else 0.0
    corrupted_bf1_macro = sum(corrupted_bf1) / len(corrupted_bf1) if corrupted_bf1 else 0.0
    rgb_only_iou = float(summarize(rgb_totals)['roof_iou'] or 0.0)
    return {
        'initial_corrupted_macro_iou': round(corrupted_init_macro, 6),
        'round1_corrupted_macro_iou': round(corrupted_r1_macro, 6),
        'final_corrupted_macro_iou': round(corrupted_macro, 6),
        'final_corrupted_boundary_f1_2px': round(corrupted_bf1_macro, 6),
        'clean_iou': round(clean_final, 6),
        'rgb_only_iou': round(rgb_only_iou, 6),
        'selection_score': round(0.5 * corrupted_macro + 0.5 * clean_final, 6),
        'corrupted_repaired_pixels': tot_rep,
        'corrupted_damaged_pixels': tot_dmg,
        'corrupted_net_errors_removed': tot_rep - tot_dmg,
        'corrupted_edit_precision': round(tot_rep / tot_chg, 6) if tot_chg > 0 else 1.0,
        'by_mode': by_mode,
    }


def _run_training_stage(
    stage_name: str,
    loss_stage: str,
    epochs: int,
    lr: float,
    model: UnifiedRoofCorrector,
    ddp_model,
    loss_fn: UnifiedCorrectionLoss,
    args,
    config: dict,
    settings: dict,
    device: torch.device,
    rank: int,
    world: int,
    calib_loader,
    run_dir: Path,
    eval_use_gate: bool,
    start_epoch_offset: int = 0,
    multiscale_aug: bool = False,
    early_stop_patience: int = 0,
    early_stop_min_delta: float = 1e-4,
) -> Path:
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=config['weight_decay'])
    sample_ds = CleanMixedEpisodes(args.cache, settings, 0, config['excluded_groups'], config['clean_every'])
    batches = len(make_loader(sample_ds, settings, True, world > 1))
    accum = settings['gradient_accumulation']
    total_steps = max(epochs * math.ceil(batches / accum), 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(s / total_steps, 1.0))),
    )
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if device.type == 'cuda' and config['precision'] == 'bfloat16'
        else nullcontext()
    )

    best_score = -1.0
    no_improve = 0
    best_path = run_dir / f'best_{stage_name}.pt'
    for ep in range(epochs):
        t0 = time.time()
        ddp_model.train()
        if loss_stage == 'accept_only':
            model.eval()
            model.accept_head.train()

        ds = CleanMixedEpisodes(args.cache, settings, start_epoch_offset + ep, config['excluded_groups'], config['clean_every'])
        loader = make_loader(ds, settings, True, world > 1)
        if world > 1 and hasattr(loader.sampler, 'set_epoch'):
            loader.sampler.set_epoch(start_epoch_offset + ep)

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        steps_in_epoch = 0

        for step_idx, batch in enumerate(loader):
            batch = materialize_batch(batch, pin_memory=(device.type == 'cuda'))
            rgb = batch['rgb'].to(device, non_blocking=True)
            initial = batch['initial'].to(device, non_blocking=True)
            reference = batch['reference'].to(device, non_blocking=True)
            valid = batch['valid'].to(device, non_blocking=True)
            if multiscale_aug:
                rgb, initial, reference, valid = _apply_multiscale_aug(rgb, initial, reference, valid)

            use_gate = (loss_stage == 'accept_only') and (step_idx % 2 == 1)
            is_sync = ((step_idx + 1) % accum == 0) or (step_idx + 1 == len(loader))
            sync_ctx = ddp_model.no_sync() if (world > 1 and not is_sync) else nullcontext()

            with sync_ctx:
                with amp_ctx:
                    # 通过 ddp_model.forward 调用，确保多卡梯度正确同步
                    rollout_out = ddp_model(
                        rgb,
                        initial,
                        run_rollout=True,
                        rounds=config['rounds'],
                        use_accept_gate=use_gate,
                        accept_rule=config['default_accept_rule'],
                        early_stop_tol=0.0,
                    )
                    loss, metrics = loss_fn(rollout_out, reference, valid, stage=loss_stage)
                    scaled_loss = loss / accum
                scaled_loss.backward()

            loss_acc += float(metrics['total_loss'].item())
            steps_in_epoch += 1

            if is_sync:
                torch.nn.utils.clip_grad_norm_(trainable, config['gradient_clip'])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        if world > 1:
            dist.barrier()

        if rank == 0:
            val_metrics = evaluate_loader(
                model,
                calib_loader,
                device,
                rounds=config['rounds'],
                use_accept_gate=eval_use_gate,
                rule=config['default_accept_rule'],
                precision=config['precision'],
            )
            avg_loss = loss_acc / max(steps_in_epoch, 1)
            elapsed = time.time() - t0
            record = {
                'stage': stage_name,
                'epoch': ep + 1,
                'train_loss': round(avg_loss, 5),
                'elapsed_sec': round(elapsed, 2),
                **val_metrics,
            }
            with (run_dir / 'history.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(
                f"[{stage_name} {ep+1}/{epochs}] loss={avg_loss:.4f} "
                f"corrupted={val_metrics['final_corrupted_macro_iou']:.4f} "
                f"clean={val_metrics['clean_iou']:.4f} "
                f"rgb={val_metrics['rgb_only_iou']:.4f} "
                f"score={val_metrics['selection_score']:.4f} ({elapsed:.1f}s)",
                flush=True,
            )
            state = {
                'stage': stage_name,
                'epoch': ep + 1,
                'model': model.state_dict(),
                'config': config,
                'val_metrics': val_metrics,
            }
            atomic_checkpoint(run_dir / 'last.pt', state)
            improved = val_metrics['selection_score'] > (best_score + early_stop_min_delta)
            if improved or best_score < 0.0:
                best_score = val_metrics['selection_score']
                no_improve = 0
                atomic_checkpoint(best_path, state)
                atomic_checkpoint(run_dir / 'best.pt', state)
            else:
                no_improve += 1

        stop_flag = torch.tensor(
            [1 if (early_stop_patience > 0 and no_improve >= early_stop_patience) else 0],
            device=device,
            dtype=torch.int64,
        )
        if world > 1:
            dist.broadcast(stop_flag, src=0)
            dist.barrier()
        if int(stop_flag.item()) == 1:
            if rank == 0:
                print(
                    f"[{stage_name}] 触发早停：连续 {no_improve} 轮未超过历史最佳 "
                    f"(best_score={best_score:.4f}, min_delta={early_stop_min_delta})",
                    flush=True,
                )
            break
    return best_path


def main():
    parser = argparse.ArgumentParser(description='统一屋顶标注纠错模型 v2 训练与评估')
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--config', default=str(MODULE_DIR / 'configs' / 'exp1_r18_logit_base.json'))
    parser.add_argument('--imagenet-file', default=None)
    parser.add_argument('--run-name', default='unified_v2')
    parser.add_argument('--functional-test', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--checkpoint', default=None)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    work = configure_runtime(args.work_root)
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))

    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
    else:
        device = torch.device('cpu')

    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo', timeout=timedelta(minutes=90))

    try:
        seed_everything(config['seed'])
        settings = {
            'patch_size': config['patch_size'],
            'rounds': config['rounds'],
            'batch_per_gpu': config['batch_per_gpu'],
            'gradient_accumulation': config['gradient_accumulation'],
            'workers_per_gpu': config['workers_per_gpu'],
            'precision': config['precision'],
            'train_crops_per_image': config.get('train_crops_per_image', 2),
            'validation_crops_per_image': 1,
            'seed': config['seed'],
            'validation_seed': config['seed'] + 777,
            'calibration_fraction': 0.5,
            'calibration_seed': 20261104,
            'release_current_below': 0.5,
            'release_candidate_threshold': 0.85,
        }
        manifest, partition = prepare_partition(args.cache, settings, functional_only=args.functional_test, verify=(rank == 0))
        run_dir = work / 'runs' / args.run_name
        if rank == 0:
            run_dir.mkdir(parents=True, exist_ok=True)
            write_json(run_dir / 'config_used.json', config)
            write_json(run_dir / 'partition.json', partition)

        model_cfg = config.get('model', {})
        imagenet_file = args.imagenet_file or model_cfg.get('imagenet_file')
        model = UnifiedRoofCorrector(
            encoder_name=model_cfg.get('encoder_name', 'resnet18'),
            imagenet_file=imagenet_file,
            vendor_dir=model_cfg.get('vendor_dir'),
            use_warp=model_cfg.get('use_warp', False),
            use_aspp=model_cfg.get('use_aspp', False),
            use_highfreq=model_cfg.get('use_highfreq', False),
            use_conflict_fusion=model_cfg.get('use_conflict_fusion', False),
            use_logit_residual=model_cfg.get('use_logit_residual', True),
            logit_scale=model_cfg.get('logit_scale', 8.0),
            detach_accept_inputs=model_cfg.get('detach_accept_inputs', True),
        ).to(device)

        if args.checkpoint:
            ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
            model.load_state_dict(ckpt['model'], strict=True)

        if not args.eval_only:
            loss_fn = UnifiedCorrectionLoss(**config['loss_weights']).to(device)
            calib_loader = build_val_loader(args.cache, settings, partition['calibration_groups'], config['excluded_groups']) if rank == 0 else None
            seed_everything(config['seed'] + rank * 1000003)

            proposal_epochs = config.get('proposal_epochs', config.get('epochs', 30))
            finetune_1024_epochs = config.get('finetune_1024_epochs', 0)
            accept_epochs = config.get('accept_epochs', 6)
            use_ms_aug = bool(config.get('multiscale_aug', False))
            early_stop_patience = int(config.get('early_stop_patience', 3))
            early_stop_min_delta = float(config.get('early_stop_min_delta', 1e-4))

            # 阶段 1：解耦训练纯影像头 + 连续提议头（同时接受头在 detach 输入上热身，互不干扰）
            model.unfreeze_all()
            ddp_stage1 = DDP(model, device_ids=[local] if device.type == 'cuda' else None, find_unused_parameters=False) if world > 1 else model
            best_s1 = _run_training_stage(
                stage_name='stage1_proposal',
                loss_stage='joint',
                epochs=proposal_epochs,
                lr=config['learning_rate'],
                model=model,
                ddp_model=ddp_stage1,
                loss_fn=loss_fn,
                args=args,
                config=config,
                settings=settings,
                device=device,
                rank=rank,
                world=world,
                calib_loader=calib_loader,
                run_dir=run_dir,
                eval_use_gate=False,
                start_epoch_offset=0,
                multiscale_aug=use_ms_aug,
                early_stop_patience=early_stop_patience,
                early_stop_min_delta=early_stop_min_delta,
            )

            # 可选阶段 1.5：1024 原图短程微调（消除 512 训练到 1024 推理的感受野与目标尺度偏移）
            if finetune_1024_epochs > 0:
                if best_s1.exists():
                    ckpt = torch.load(best_s1, map_location='cpu', weights_only=False)
                    model.load_state_dict(ckpt['model'], strict=True)
                ft_settings = dict(settings)
                ft_settings.update(
                    patch_size=config['native_eval_size'],
                    batch_per_gpu=1,
                    gradient_accumulation=max(1, config['batch_per_gpu'] * config['gradient_accumulation']),
                    train_crops_per_image=1,
                    validation_crops_per_image=1,
                )
                calib_1024 = build_val_loader(args.cache, ft_settings, partition['calibration_groups'], config['excluded_groups']) if rank == 0 else None
                best_s1 = _run_training_stage(
                    stage_name='stage1_1024ft',
                    loss_stage='joint',
                    epochs=finetune_1024_epochs,
                    lr=config.get('finetune_1024_lr', config['learning_rate'] * 0.25),
                    model=model,
                    ddp_model=ddp_stage1,
                    loss_fn=loss_fn,
                    args=args,
                    config=config,
                    settings=ft_settings,
                    device=device,
                    rank=rank,
                    world=world,
                    calib_loader=calib_1024,
                    run_dir=run_dir,
                    eval_use_gate=False,
                    start_epoch_offset=proposal_epochs,
                    multiscale_aug=False,
                    early_stop_patience=early_stop_patience,
                    early_stop_min_delta=early_stop_min_delta,
                )

            # 阶段 2：从阶段 1(或 1024微调) 最佳权重出发，冻结主干与提议头，专训多尺度接受头
            if accept_epochs > 0:
                if best_s1.exists():
                    ckpt = torch.load(best_s1, map_location='cpu', weights_only=False)
                    model.load_state_dict(ckpt['model'], strict=True)
                model.freeze_for_accept_stage()
                ddp_stage2 = DDP(model, device_ids=[local] if device.type == 'cuda' else None, find_unused_parameters=False) if world > 1 else model
                _run_training_stage(
                    stage_name='stage2_accept',
                    loss_stage='accept_only',
                    epochs=accept_epochs,
                    lr=config.get('accept_learning_rate', config['learning_rate'] * 0.5),
                    model=model,
                    ddp_model=ddp_stage2,
                    loss_fn=loss_fn,
                    args=args,
                    config=config,
                    settings=settings,
                    device=device,
                    rank=rank,
                    world=world,
                    calib_loader=calib_loader,
                    run_dir=run_dir,
                    eval_use_gate=True,
                    start_epoch_offset=proposal_epochs + finetune_1024_epochs,
                    multiscale_aug=False,
                    early_stop_patience=early_stop_patience,
                    early_stop_min_delta=early_stop_min_delta,
                )
                model.unfreeze_all()

        # Rank 0 执行 1024 原图校准（含裸提议对照 + 精细门控网格）与锁定审核
        if rank == 0:
            best_ckpt = run_dir / 'best.pt'
            if best_ckpt.exists():
                ckpt = torch.load(best_ckpt, map_location='cpu', weights_only=False)
                model.load_state_dict(ckpt['model'], strict=True)

            native_settings = dict(settings)
            native_settings.update(patch_size=config['native_eval_size'], batch_per_gpu=1, validation_crops_per_image=1)
            calib_native = build_val_loader(args.cache, native_settings, partition['calibration_groups'], config['excluded_groups'])
            audit_native = build_val_loader(args.cache, native_settings, partition['audit_groups'], config['excluded_groups'])

            # 先评裸提议（不启用接受门控）作为对照
            calib_nogate = evaluate_loader(
                model, calib_native, device,
                rounds=config['max_rounds_eval'],
                use_accept_gate=False,
                rule=config['default_accept_rule'],
                precision=config['precision'],
            )
            audit_nogate = evaluate_loader(
                model, audit_native, device,
                rounds=config['max_rounds_eval'],
                use_accept_gate=False,
                rule=config['default_accept_rule'],
                precision=config['precision'],
            )

            best_rule = config['default_accept_rule']
            best_calib = None
            for cand_rule in CALIBRATION_GRID:
                res = evaluate_loader(
                    model, calib_native, device,
                    rounds=config['max_rounds_eval'],
                    use_accept_gate=True,
                    rule=cand_rule,
                    precision=config['precision'],
                    fast_calib=True,
                )
                if res['clean_iou'] >= 0.99:
                    if best_calib is None or res['final_corrupted_macro_iou'] > best_calib['final_corrupted_macro_iou']:
                        best_calib = res
                        best_rule = cand_rule

            clean_pass = best_calib is not None
            best_calib = evaluate_loader(
                model, calib_native, device,
                rounds=config['max_rounds_eval'],
                use_accept_gate=True,
                rule=best_rule,
                precision=config['precision'],
                fast_calib=False,
            )

            audit_res = evaluate_loader(
                model, audit_native, device,
                rounds=config['max_rounds_eval'],
                use_accept_gate=True,
                rule=best_rule,
                precision=config['precision'],
            )
            audit_tta4 = evaluate_tta4_r1_nogate(
                model, audit_native, device, precision=config['precision']
            )
            final_report = {
                'run_name': args.run_name,
                'encoder_name': model.encoder_name,
                'modules': {
                    'use_warp': model.use_warp,
                    'use_aspp': model.use_aspp,
                    'use_highfreq': model.use_highfreq,
                    'use_conflict_fusion': model.use_conflict_fusion,
                    'boundary_weight': config['loss_weights'].get('boundary_weight', 1.0),
                    'use_focal_tversky': config['loss_weights'].get('use_focal_tversky', False),
                    'multiscale_aug': config.get('multiscale_aug', False),
                    'finetune_1024_epochs': config.get('finetune_1024_epochs', 0),
                },
                'total_parameters': sum(p.numel() for p in model.parameters()),
                'clean_threshold_met_on_calib': clean_pass,
                'selected_rule': best_rule,
                'calibrate_1024_nogate': calib_nogate,
                'audit_1024_nogate': audit_nogate,
                'calibrate_1024_gated': best_calib,
                'audit_1024_gated': audit_res,
                'audit_1024_r1_nogate_tta4': audit_tta4,
            }
            write_json(run_dir / 'final_report.json', final_report)
            print('=== 1024 Audit Result ===', json.dumps(final_report, ensure_ascii=False, indent=2), flush=True)

    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
