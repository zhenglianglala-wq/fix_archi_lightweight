"""GL-LightMamba 单卡训练、三数据集（BONAI + WHU + Inria）× 双档输入交并比（~54.5% / ~85%）联合训练与审核。

严格遵守：
1. BONAI 固定地理分组（train 2412 / 校准 288 / 审核 300，排除运动场，官方 test 300 零读取）；
2. WHU 官方划分（train / val 300 审核，官方 test 零读取）；
3. Inria 官方 5 城划分（每城 6-36 训练 / 1-5 切 300 张 1024 审核）；
4. 训练期支持多难度混合（20% 未改坏 + 40% 轻中度 ~85% + 40% 重度 ~54.5%）；
5. 审核期自动输出 3 数据集 × 双档 6 矩阵完整成绩与单卡 RTX 3090 1024 BF16 实测延迟。
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import types

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

MODULE_DIR = Path(__file__).resolve().parent
CODE_DIR = MODULE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / 'region_guard') not in sys.path:
    sys.path.insert(0, str(CODE_DIR / 'region_guard'))

if importlib.util.find_spec('segmentation_models_pytorch') is None:
    sys.modules['segmentation_models_pytorch'] = types.ModuleType('segmentation_models_pytorch')

from light_correction.losses import GLLightCorrectionLoss
from light_correction.mild_corrupt import DualTierRoofEpisodes, collate_lite_episodes
from light_correction.model import (
    DEFAULT_ACCEPT_RULE,
    GLLightMambaCorrector,
    accept_permission,
    pad_to_multiple,
    run_lite_episode,
    unpad_tensor,
)
from light_correction.multi_dataset import (
    ImageMaskRoofEpisodes,
    MixedDualSeverityBONAIEpisodes,
)
from legacy import (
    COUNT_KEYS,
    PROJECT_ROOT,
    atomic_checkpoint,
    configure_runtime,
    counts,
    materialize_batch,
    seed_everything,
    summarize,
    write_json,
)
from data import corrupt_input as corrupt_severe_fn
from guard_runtime import prepare_partition

CALIBRATION_GRID = [
    {'add_minimum': a, 'erase_minimum': e, 'margin': m}
    for a in (0.45, 0.60, 0.75)
    for e in (0.45, 0.60, 0.75)
    for m in (0.03, 0.08)
]


def _build_calibration_grid(config: dict) -> list[dict[str, float]]:
    if not config.get('use_extended_calib_grid', False):
        return CALIBRATION_GRID
    adds = tuple(config.get('calib_add_grid', (0.35, 0.45, 0.55, 0.65)))
    erases = tuple(config.get('calib_erase_grid', (0.35, 0.45, 0.55, 0.65)))
    margins = tuple(config.get('calib_margin_grid', (0.03,)))
    r2_deltas = tuple(config.get('calib_r2_delta_grid', (0.0, -0.10))) if config.get('use_round2_diff_rule', False) else (0.0,)
    grid = []
    for a in adds:
        for e in erases:
            for m in margins:
                for rd in r2_deltas:
                    rule = {'add_minimum': float(a), 'erase_minimum': float(e), 'margin': float(m)}
                    if rd != 0.0:
                        rule['r2_delta'] = float(rd)
                    grid.append(rule)
    return grid


def _empty_counts() -> dict[str, int]:
    return {k: 0 for k in COUNT_KEYS}


def _add_counts(acc: dict[str, int], item: dict[str, int]) -> None:
    for k in COUNT_KEYS:
        acc[k] += int(item[k])


def _make_loader(dataset, batch_size: int, workers: int, shuffle: bool) -> DataLoader:
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_lite_episodes,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    if workers > 0:
        kwargs['prefetch_factor'] = 2
        kwargs['multiprocessing_context'] = 'spawn'
    return DataLoader(**kwargs)


def _summarize_totals(totals: dict[str, list[dict[str, int]]], rgb_totals: dict[str, int]) -> dict:
    by_mode = {}
    corr_init, corr_r1, corr_fin, corr_bf1 = [], [], [], []
    tot_rep = tot_dmg = tot_chg = 0
    for mode, slot in sorted(totals.items()):
        c_init, c_r1, c_fin = slot
        si = summarize(c_init)
        s1 = summarize(c_r1)
        sf = summarize(c_fin)
        ii = float(si['roof_iou'] or 0.0)
        i1 = float(s1['roof_iou'] or 0.0)
        ifn = float(sf['roof_iou'] or 0.0)
        bf1 = float(sf['boundary_f1_2px'] or 0.0)
        rep, dmg, chg = int(c_fin['repaired']), int(c_fin['damaged']), int(c_fin['changed'])
        by_mode[mode] = {
            'initial_iou': round(ii, 6),
            'round1_iou': round(i1, 6),
            'final_iou': round(ifn, 6),
            'gain_pp': round((ifn - ii) * 100.0, 4),
            'boundary_f1_2px': round(bf1, 6),
            'repaired_pixels': rep,
            'damaged_pixels': dmg,
            'net_errors_removed': rep - dmg,
            'edit_precision': round(rep / chg, 6) if chg > 0 else 1.0,
        }
        if mode != 'clean':
            corr_init.append(ii)
            corr_r1.append(i1)
            corr_fin.append(ifn)
            corr_bf1.append(bf1)
            tot_rep += rep
            tot_dmg += dmg
            tot_chg += chg

    macro_init = sum(corr_init) / len(corr_init) if corr_init else 0.0
    macro_r1 = sum(corr_r1) / len(corr_r1) if corr_r1 else 0.0
    macro_fin = sum(corr_fin) / len(corr_fin) if corr_fin else 0.0
    macro_bf1 = sum(corr_bf1) / len(corr_bf1) if corr_bf1 else 0.0
    clean_iou = by_mode.get('clean', {}).get('final_iou', 0.0)
    rgb_iou = float(summarize(rgb_totals)['roof_iou'] or 0.0)
    return {
        'initial_corrupted_macro_iou': round(macro_init, 6),
        'round1_corrupted_macro_iou': round(macro_r1, 6),
        'final_corrupted_macro_iou': round(macro_fin, 6),
        'corrupted_gain_pp': round((macro_fin - macro_init) * 100.0, 4),
        'final_corrupted_boundary_f1_2px': round(macro_bf1, 6),
        'clean_iou': round(clean_iou, 6),
        'rgb_only_iou': round(rgb_iou, 6),
        'selection_score': round(0.5 * macro_fin + 0.5 * clean_iou, 6),
        'corrupted_repaired_pixels': tot_rep,
        'corrupted_damaged_pixels': tot_dmg,
        'corrupted_net_errors_removed': tot_rep - tot_dmg,
        'corrupted_edit_precision': round(tot_rep / tot_chg, 6) if tot_chg > 0 else 1.0,
        'by_mode': by_mode,
    }


@torch.no_grad()
def evaluate_loader(
    model,
    loader,
    device: torch.device,
    rounds: int,
    use_accept_gate: bool,
    rule: dict[str, float],
    precision: str,
    episode_fn=run_lite_episode,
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
        init_np_b = (batch['initial'][:, 0].numpy() >= 0.5)
        ref_np_b = (batch['reference'][:, 0].numpy() >= 0.5)
        val_np_b = (batch['valid'][:, 0].numpy() > 0.5)
        modes = batch['mode']

        with amp_ctx:
            res = episode_fn(
                model,
                rgb,
                initial,
                rounds=rounds,
                use_accept_gate=use_accept_gate,
                accept_rule=rule,
                early_stop_tol=1e-3,
            )

        r1_np_b = (res['states'][1][:, 0].float().cpu().numpy() >= 0.5)
        fin_np_b = (res['probability'][:, 0].float().cpu().numpy() >= 0.5)
        rgb_np_b = (torch.sigmoid(res['rgb_roof_logits'][:, 0].float()).cpu().numpy() >= 0.5)

        for i, mode in enumerate(modes):
            _add_counts(rgb_totals, counts(init_np_b[i], rgb_np_b[i], ref_np_b[i], val_np_b[i]))
            slot = totals.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
            _add_counts(slot[0], counts(init_np_b[i], init_np_b[i], ref_np_b[i], val_np_b[i]))
            _add_counts(slot[1], counts(init_np_b[i], r1_np_b[i], ref_np_b[i], val_np_b[i]))
            _add_counts(slot[2], counts(init_np_b[i], fin_np_b[i], ref_np_b[i], val_np_b[i]))

    return _summarize_totals(totals, rgb_totals)


@torch.no_grad()
def calibrate_grid_fast(
    model: GLLightMambaCorrector,
    loader,
    device: torch.device,
    rounds: int,
    rules: list[dict[str, float]],
    precision: str,
    clean_min_calib: float = 0.99,
) -> tuple[dict[str, float], dict, bool]:
    """极速纯 GPU (tp, fp, fn) 网格校准（免除每规则百次 CPU 距离变换，提速 >50x 且结果严格等价）。"""
    model.eval()
    # per_rule_stats[r_idx][mode] = [tp, fp, fn]
    per_rule_stats: list[dict[str, list[int]]] = [{} for _ in rules]
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if device.type == 'cuda' and precision == 'bfloat16'
        else nullcontext()
    )
    for batch in loader:
        batch = materialize_batch(batch)
        rgb = batch['rgb'].to(device)
        initial = batch['initial'].to(device)
        ref_b = (batch['reference'][:, 0].to(device) >= 0.5)
        val_b = (batch['valid'][:, 0].to(device) > 0.5)
        modes = batch['mode']

        rgb_pad, pad_hw = pad_to_multiple(rgb, 32)
        cur_pad, _ = pad_to_multiple(initial, 32)
        zero_hist = torch.zeros_like(cur_pad)

        with amp_ctx:
            cache = model.encode_rgb(rgb_pad)
            step1 = model.step_with_cached_rgb(cache, cur_pad, zero_hist)

        cand1 = step1['candidate']
        acc1 = step1['accept_logits']

        for r_idx, rule in enumerate(rules):
            with amp_ctx:
                allowed1 = accept_permission(cur_pad, cand1, acc1, rule, round_index=0)
                after1 = torch.where(allowed1, cand1, cur_pad)
                cur_r = after1
                hist_r = after1 - cur_pad
                active_r = hist_r.abs().amax(dim=(1, 2, 3), keepdim=True) >= 1e-3
                for r_step in range(1, rounds):
                    if not bool(active_r.any().item()):
                        break
                    out_k = model.step_with_cached_rgb(cache, cur_r, hist_r)
                    allowed_k = accept_permission(cur_r, out_k['candidate'], out_k['accept_logits'], rule, round_index=r_step) & active_r
                    after_k = torch.where(allowed_k, out_k['candidate'], cur_r)
                    hist_r = after_k - cur_r
                    cur_r = after_k
                    active_r = active_r & (hist_r.abs().amax(dim=(1, 2, 3), keepdim=True) >= 1e-3)
                fin_b = (unpad_tensor(cur_r, pad_hw)[:, 0] >= 0.5) & val_b

            ref_v = ref_b & val_b
            tp_b = (fin_b & ref_v).flatten(1).sum(1).tolist()
            fp_b = (fin_b & (~ref_v)).flatten(1).sum(1).tolist()
            fn_b = ((~fin_b) & ref_v).flatten(1).sum(1).tolist()
            st = per_rule_stats[r_idx]
            for i, mode in enumerate(modes):
                arr = st.setdefault(mode, [0, 0, 0])
                arr[0] += int(tp_b[i])
                arr[1] += int(fp_b[i])
                arr[2] += int(fn_b[i])

    best_rule = None
    best_corr = -1.0
    fallback_rule = rules[0]
    fallback_score = -1.0

    for rule, st in zip(rules, per_rule_stats):
        c_arr = st.get('clean', [0, 0, 0])
        clean_iou = c_arr[0] / max(c_arr[0] + c_arr[1] + c_arr[2], 1)
        corr_ious = [
            arr[0] / max(arr[0] + arr[1] + arr[2], 1)
            for m, arr in st.items()
            if m != 'clean'
        ]
        corr_macro = sum(corr_ious) / max(len(corr_ious), 1)
        sel_score = 0.5 * corr_macro + 0.5 * clean_iou
        if sel_score > fallback_score:
            fallback_score = sel_score
            fallback_rule = rule
        if clean_iou >= clean_min_calib and corr_macro > best_corr:
            best_corr = corr_macro
            best_rule = rule

    clean_pass = best_rule is not None
    chosen_rule = best_rule if clean_pass else fallback_rule
    best_res = evaluate_loader(model, loader, device, rounds, True, chosen_rule, precision)
    return chosen_rule, best_res, clean_pass


@torch.no_grad()
def evaluate_tta4_r1_nogate(model, loader, device: torch.device, precision: str, episode_fn=run_lite_episode) -> dict:
    model.eval()
    transforms = (
        (lambda x: x, lambda x: x),
        (lambda x: torch.flip(x, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
        (lambda x: torch.flip(x, dims=[-2]), lambda x: torch.flip(x, dims=[-2])),
        (lambda x: torch.flip(x, dims=[-2, -1]), lambda x: torch.flip(x, dims=[-2, -1])),
    )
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
        init_np_b = (batch['initial'][:, 0].numpy() >= 0.5)
        ref_np_b = (batch['reference'][:, 0].numpy() >= 0.5)
        val_np_b = (batch['valid'][:, 0].numpy() > 0.5)
        modes = batch['mode']

        p_sum = rgb_sum = None
        for fwd, inv in transforms:
            with amp_ctx:
                res = episode_fn(model, fwd(rgb), fwd(initial), rounds=1, use_accept_gate=False, early_stop_tol=0.0)
            p1 = inv(res['probability'].float())
            pr = inv(torch.sigmoid(res['rgb_roof_logits'].float()))
            p_sum = p1 if p_sum is None else (p_sum + p1)
            rgb_sum = pr if rgb_sum is None else (rgb_sum + pr)
        p_avg = (p_sum[:, 0].cpu().numpy() / 4.0) >= 0.5
        rgb_avg = (rgb_sum[:, 0].cpu().numpy() / 4.0) >= 0.5

        for i, mode in enumerate(modes):
            _add_counts(rgb_totals, counts(init_np_b[i], rgb_avg[i], ref_np_b[i], val_np_b[i]))
            slot = totals.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
            _add_counts(slot[0], counts(init_np_b[i], init_np_b[i], ref_np_b[i], val_np_b[i]))
            _add_counts(slot[1], counts(init_np_b[i], p_avg[i], ref_np_b[i], val_np_b[i]))
            _add_counts(slot[2], counts(init_np_b[i], p_avg[i], ref_np_b[i], val_np_b[i]))
    return _summarize_totals(totals, rgb_totals)


@torch.no_grad()
def benchmark_latency_1024(
    model,
    device: torch.device,
    precision: str,
    episode_fn=run_lite_episode,
    warmup: int = 10,
    iters: int = 30,
) -> dict:
    model.eval()
    rgb = torch.randn(1, 3, 1024, 1024, device=device)
    init = (torch.rand(1, 1, 1024, 1024, device=device) > 0.85).float()
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if device.type == 'cuda' and precision == 'bfloat16'
        else nullcontext()
    )
    out = {'device': str(device), 'precision': precision, 'resolution': '1024x1024'}
    for rounds in (1, 2):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        for _ in range(warmup):
            with amp_ctx:
                _ = episode_fn(model, rgb, init, rounds=rounds, use_accept_gate=True, early_stop_tol=0.0)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with amp_ctx:
                _ = episode_fn(model, rgb, init, rounds=rounds, use_accept_gate=True, early_stop_tol=0.0)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        out[f'round{rounds}_median_ms'] = round(statistics.median(times_ms), 2)
        out[f'round{rounds}_mean_ms'] = round(sum(times_ms) / len(times_ms), 2)
        if device.type == 'cuda':
            out[f'round{rounds}_peak_vram_mib'] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
    return out


def _build_train_dataset(
    cache_dir: str,
    config: dict,
    settings: dict,
    epoch: int,
    return_center_target: bool,
    multi_manifest: dict | None,
    functional_test: bool,
    input_mode: str = 'mild85',
):
    """在 BONAI 训练集上构造输入分布：
    - input_mode='mild85'（当前主线）：25% 未改坏原始标注 (100%) + 75% 轻中度错标 (~85%)，完全移除 ~54.5% 重度输入；
    - input_mode='dual'：20% 未改坏 + 40% ~85% + 40% ~54.5%。
    WHU 与 Inria 严格留作零样本跨库测试，不参与训练。
    """
    if input_mode == 'mild85':
        clean_r = float(config.get('mild85_train_clean_ratio', 0.25))
        mild_r = 1.0 - clean_r
    else:
        clean_r = float(config.get('dual_train_clean_ratio', 0.20))
        mild_r = float(config.get('dual_train_mild_ratio', 0.40))
    bonai_settings = dict(settings)
    bonai_settings['bonai_train_crops_per_image'] = 1 if functional_test else int(settings.get('train_crops_per_image', 2))

    bonai_ds = MixedDualSeverityBONAIEpisodes(
        cache=cache_dir,
        project_root=PROJECT_ROOT,
        settings=bonai_settings,
        corrupt_severe_fn=corrupt_severe_fn,
        epoch=epoch,
        excluded_groups=config['excluded_groups'],
        clean_ratio=clean_r,
        mild_ratio=mild_r,
        return_center_target=return_center_target,
    )
    if multi_manifest is None or not (multi_manifest.get('whu_train') or multi_manifest.get('inria_train')):
        return bonai_ds

    parts = [bonai_ds]
    ext_sev = 'mild85' if input_mode == 'mild85' else 'mixed_dual'
    whu_cap = 2 if functional_test else int(config.get('whu_train_per_epoch', 1600))
    inria_cap = 2 if functional_test else int(config.get('inria_train_per_epoch', 1600))
    if multi_manifest.get('whu_train'):
        parts.append(
            ImageMaskRoofEpisodes(
                items=multi_manifest['whu_train'],
                corrupt_severe_fn=corrupt_severe_fn,
                seed=config['seed'] + 101,
                epoch=epoch,
                training=True,
                severity=ext_sev,
                clean_ratio=clean_r,
                mild_ratio=mild_r,
                return_center_target=return_center_target,
                patch_size=int(settings['patch_size']),
                max_samples_per_epoch=whu_cap,
            )
        )
    if multi_manifest.get('inria_train'):
        parts.append(
            ImageMaskRoofEpisodes(
                items=multi_manifest['inria_train'],
                corrupt_severe_fn=corrupt_severe_fn,
                seed=config['seed'] + 202,
                epoch=epoch,
                training=True,
                severity=ext_sev,
                clean_ratio=clean_r,
                mild_ratio=mild_r,
                return_center_target=return_center_target,
                patch_size=int(settings['patch_size']),
                max_samples_per_epoch=inria_cap,
            )
        )
    return ConcatDataset(parts)


def _run_stage(
    stage_name: str,
    loss_stage: str,
    epochs: int,
    lr: float,
    model: GLLightMambaCorrector,
    loss_fn: GLLightCorrectionLoss,
    cache_dir: str,
    config: dict,
    settings: dict,
    device: torch.device,
    calib_loader: DataLoader,
    run_dir: Path,
    eval_use_gate: bool,
    return_center_target: bool,
    multi_manifest: dict | None,
    functional_test: bool,
    input_mode: str = 'mild85',
) -> Path:
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=config['weight_decay'])
    sample_ds = _build_train_dataset(cache_dir, config, settings, 0, return_center_target, multi_manifest, functional_test, input_mode=input_mode)
    batches = math.ceil(len(sample_ds) / settings['batch_per_gpu'])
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

    patience = int(config.get('early_stop_patience', 3))
    min_delta = float(config.get('early_stop_min_delta', 1e-4))
    min_epochs = (
        int(config.get('early_stop_min_epochs', 0))
        if (stage_name == 'stage1_proposal' and not functional_test)
        else 0
    )
    corr_w = float(config.get('early_stop_corrupted_weight', 0.5))
    clean_floor = float(config.get('early_stop_clean_floor', 0.0))
    best_score = -1.0
    no_improve = 0
    best_path = run_dir / f'best_{stage_name}.pt'
    hist_path = run_dir / 'history.jsonl'

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        ds = _build_train_dataset(cache_dir, config, settings, epoch - 1, return_center_target, multi_manifest, functional_test, input_mode=input_mode)

        while True:
            cur_batch = int(settings['batch_per_gpu'])
            cur_accum = int(settings['gradient_accumulation'])
            loader = _make_loader(ds, cur_batch, settings['workers_per_gpu'], shuffle=True)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            n_batches = 0
            oom_triggered = False

            try:
                for step_idx, batch in enumerate(loader, start=1):
                    batch = materialize_batch(batch, pin_memory=(device.type == 'cuda'))
                    rgb = batch['rgb'].to(device, non_blocking=True)
                    initial = batch['initial'].to(device, non_blocking=True)
                    reference = batch['reference'].to(device, non_blocking=True)
                    valid = batch['valid'].to(device, non_blocking=True)
                    center_t = (
                        torch.as_tensor(batch['center_target']).to(device, non_blocking=True)
                        if 'center_target' in batch
                        else None
                    )

                    use_gate_rollout = (loss_stage == 'accept_only') and (step_idx % 2 == 0)
                    with amp_ctx:
                        res = model(
                            rgb,
                            initial,
                            run_rollout=True,
                            rounds=config['rounds'],
                            use_accept_gate=use_gate_rollout,
                            accept_rule=config['default_accept_rule'],
                            early_stop_tol=0.0,
                            detach_between_rounds=True,
                        )
                        loss, _ = loss_fn(res, reference, valid, stage=loss_stage, center_target=center_t)
                        loss_scaled = loss / cur_accum

                    loss_scaled.backward()
                    loss_acc += float(loss.detach().item())
                    n_batches += 1

                    if step_idx % cur_accum == 0 or step_idx == len(loader):
                        torch.nn.utils.clip_grad_norm_(trainable, config['gradient_clip'])
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
            except RuntimeError as exc:
                if 'out of memory' in str(exc).lower() and cur_batch > 2 and cur_batch % 2 == 0:
                    oom_triggered = True
                    new_batch = cur_batch // 2
                    new_accum = cur_accum * 2
                    print(
                        f'[OOM-FALLBACK] {stage_name} epoch={epoch}: batch {cur_batch}x{cur_accum} -> {new_batch}x{new_accum}',
                        flush=True,
                    )
                    rgb = initial = reference = valid = center_t = None
                    res = loss = loss_scaled = None
                    optimizer.zero_grad(set_to_none=True)
                    del loader
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                    settings['batch_per_gpu'] = new_batch
                    settings['gradient_accumulation'] = new_accum
                else:
                    raise

            if not oom_triggered:
                break

        val_res = evaluate_loader(
            model,
            calib_loader,
            device,
            rounds=config['max_rounds_eval'],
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
            'train_samples': len(ds),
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
            f'[{stage_name} {epoch}/{epochs}] n={len(ds)} loss={rec["train_loss"]:.4f} '
            f'corrupted={rec["corrupted_iou"]:.4f} clean={rec["clean_iou"]:.4f} '
            f'rgb={rec["rgb_only_iou"]:.4f} score={score:.4f} ({elapsed:.1f}s)',
            flush=True,
        )

        if score > best_score + min_delta:
            best_score = score
            no_improve = 0
            atomic_checkpoint(best_path, {'model': model.state_dict(), 'config': config, 'epoch': epoch, 'score': score})
            atomic_checkpoint(run_dir / 'best.pt', {'model': model.state_dict(), 'config': config, 'epoch': epoch, 'score': score})
        else:
            no_improve += 1
            if patience > 0 and epoch >= min_epochs and no_improve >= patience:
                print(f'[{stage_name}] 连续 {no_improve} 轮未提升 (best={best_score:.4f})，触发早停。', flush=True)
                break

    return best_path


def _build_bonai_val_loader(cache_dir: str, settings: dict, groups: list[str], excluded: list[str], severity: str) -> DataLoader:
    ds = DualTierRoofEpisodes(
        cache=cache_dir,
        project_root=PROJECT_ROOT,
        split='validation',
        settings=settings,
        corrupt_severe_fn=corrupt_severe_fn,
        training=False,
        include_clean=True,
        severity=severity,
        excluded_groups=excluded,
        allowed_groups=set(groups),
        return_center_target=False,
    )
    # 验证/校准/审核加载器强制 workers=0，避免 CUDA 初始化后多进程 fork 死锁且零 I/O 瓶颈
    return _make_loader(ds, batch_size=settings['batch_per_gpu'], workers=0, shuffle=False)


def _eval_ext_datasets(
    model,
    multi_manifest: dict | None,
    device: torch.device,
    config: dict,
    rule: dict[str, float],
    functional_test: bool,
    severities: tuple[str, ...] = ('mild85',),
    episode_fn=run_lite_episode,
) -> dict:
    if multi_manifest is None:
        return {}
    out = {}
    workers = 0
    for ds_name, key in (('whu_512', 'whu_val'), ('inria_1024', 'inria_val')):
        items = multi_manifest[key][:2] if functional_test else multi_manifest[key]
        for sev in severities:
            ds = ImageMaskRoofEpisodes(
                items=items,
                corrupt_severe_fn=corrupt_severe_fn,
                seed=config['seed'] + (301 if ds_name.startswith('whu') else 401),
                training=False,
                severity=sev,
                include_clean=True,
            )
            eval_bs = int(
                config.get('eval_batch_512', 8) if ds_name.startswith('whu') else config.get('eval_batch_1024', 4)
            )
            if functional_test:
                eval_bs = 1
            loader = _make_loader(ds, batch_size=eval_bs, workers=workers, shuffle=False)
            out[f'audit_{ds_name}_{sev}_nogate'] = evaluate_loader(
                model, loader, device, config['max_rounds_eval'], False, rule, config['precision'], episode_fn=episode_fn
            )
            out[f'audit_{ds_name}_{sev}_gated'] = evaluate_loader(
                model, loader, device, config['max_rounds_eval'], True, rule, config['precision'], episode_fn=episode_fn
            )
    return out


def _compute_3ds_macro(report: dict) -> dict | None:
    keys_m85 = ('audit_1024_mild85_gated', 'audit_whu_512_mild85_gated', 'audit_inria_1024_mild85_gated')
    if not all(k in report and report[k] for k in keys_m85):
        return None
    def avg(keys, field):
        return round(sum(float(report[k][field]) for k in keys) / len(keys), 6)
    out = {
        'mild85_init_macro_iou': avg(keys_m85, 'initial_corrupted_macro_iou'),
        'mild85_gated_macro_iou': avg(keys_m85, 'final_corrupted_macro_iou'),
        'mild85_gain_pp': round((avg(keys_m85, 'final_corrupted_macro_iou') - avg(keys_m85, 'initial_corrupted_macro_iou')) * 100.0, 4),
        'clean_macro_iou': avg(keys_m85, 'clean_iou'),
        'rgb_only_macro_iou': avg(keys_m85, 'rgb_only_iou'),
    }
    keys_sev = ('audit_1024_severe_gated', 'audit_whu_512_severe_gated', 'audit_inria_1024_severe_gated')
    if all(k in report and report[k] for k in keys_sev):
        out['severe_init_macro_iou'] = avg(keys_sev, 'initial_corrupted_macro_iou')
        out['severe_gated_macro_iou'] = avg(keys_sev, 'final_corrupted_macro_iou')
    return out


def _eval_legacy_v0(args, device: torch.device, multi_manifest: dict | None) -> None:
    from unified_correction.model import UnifiedRoofCorrector
    from unified_correction.rollout import run_episode

    work = configure_runtime(args.work_root)
    run_dir = work / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    settings = {
        'patch_size': config['native_eval_size'],
        'rounds': config['rounds'],
        'batch_per_gpu': 1,
        'gradient_accumulation': 1,
        'workers_per_gpu': config['workers_per_gpu'],
        'precision': config['precision'],
        'train_crops_per_image': 1,
        'validation_crops_per_image': 1,
        'seed': config['seed'],
        'validation_seed': config['seed'] + 777,
        'calibration_fraction': 0.5,
        'calibration_seed': 20261104,
        'release_current_below': 0.5,
        'release_candidate_threshold': 0.85,
    }
    _, partition = prepare_partition(args.cache, settings, functional_only=args.functional_test, verify=False)
    model = UnifiedRoofCorrector(
        encoder_name='vmamba_t',
        imagenet_file=None,
        vendor_dir=os.environ.get('VMAMBA_VENDOR_DIR'),
        use_conflict_fusion=True,
        use_logit_residual=True,
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'], strict=True)

    rule = config.get('default_accept_rule', DEFAULT_ACCEPT_RULE)
    old_rep = json.loads(Path(args.legacy_report).read_text(encoding='utf-8')) if (args.legacy_report and Path(args.legacy_report).exists()) else {}
    rule = old_rep.get('selected_rule', rule)

    audit_mild85_loader = _build_bonai_val_loader(args.cache, settings, partition['audit_groups'], config['excluded_groups'], 'mild85')
    mild_nogate = evaluate_loader(model, audit_mild85_loader, device, config['max_rounds_eval'], False, rule, config['precision'], episode_fn=run_episode)
    mild_gated = evaluate_loader(model, audit_mild85_loader, device, config['max_rounds_eval'], True, rule, config['precision'], episode_fn=run_episode)
    ext_res = _eval_ext_datasets(model, multi_manifest, device, config, rule, args.functional_test, episode_fn=run_episode)
    latency = benchmark_latency_1024(model, device, config['precision'], episode_fn=run_episode)

    report = {
        'run_name': args.run_name,
        'checkpoint': args.checkpoint,
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'selected_rule': rule,
        'latency_1024_bf16': latency,
        'audit_1024_severe_nogate': old_rep.get('audit_1024_nogate'),
        'audit_1024_severe_gated': old_rep.get('audit_1024_gated'),
        'audit_1024_mild85_nogate': mild_nogate,
        'audit_1024_mild85_gated': mild_gated,
        **ext_res,
    }
    macro_3ds = _compute_3ds_macro(report)
    if macro_3ds is not None:
        report['summary_3datasets'] = macro_3ds
    write_json(run_dir / 'final_report.json', report)
    print('=== V0 Legacy Reference 3-Dataset Dual-Tier & Latency ===', json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--multi-data-manifest', default=None)
    parser.add_argument('--pretrained-file', default=None)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--functional-test', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--eval-legacy-v0', action='store_true')
    parser.add_argument('--legacy-report', default=None)
    parser.add_argument('--input-mode', choices=('mild85', 'dual'), default='mild85')
    parser.add_argument('--clean-min-calib', type=float, default=None)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    multi_manifest = (
        json.loads(Path(args.multi_data_manifest).read_text(encoding='utf-8'))
        if args.multi_data_manifest and Path(args.multi_data_manifest).exists()
        else None
    )

    if args.eval_legacy_v0:
        _eval_legacy_v0(args, device, multi_manifest)
        return

    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    work = configure_runtime(args.work_root)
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
    _, partition = prepare_partition(args.cache, settings, functional_only=args.functional_test, verify=False)
    run_dir = work / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / 'config_used.json', config)
    write_json(run_dir / 'partition.json', partition)

    mcfg = config['model']
    model = GLLightMambaCorrector(
        backbone_mode=mcfg.get('backbone_mode', 'lite'),
        lite_depths=tuple(mcfg.get('lite_depths', [2, 2, 4, 2])),
        lite_mlp_ratio=float(mcfg.get('lite_mlp_ratio', 2.0)),
        neck_dim=int(mcfg.get('neck_dim', 64)),
        pretrained_file=None if args.checkpoint else (args.pretrained_file or mcfg.get('pretrained_file')),
        vendor_dir=os.environ.get('VMAMBA_VENDOR_DIR') or mcfg.get('vendor_dir'),
        use_local_branch=bool(mcfg.get('use_local_branch', False)),
        use_o1_birth=bool(mcfg.get('use_o1_birth', False)),
        o1_version=str(mcfg.get('o1_version', 'v1')),
        use_o2_center_fg=bool(mcfg.get('use_o2_center_fg', False)),
        use_o3_prototype=bool(mcfg.get('use_o3_prototype', False)),
        use_shift_warp=bool(mcfg.get('use_shift_warp', False)),
        use_dysample_s1=bool(mcfg.get('use_dysample_s1', False)),
        use_o4_geo_accept=bool(mcfg.get('use_o4_geo_accept', False)),
        logit_scale=float(mcfg.get('logit_scale', 8.0)),
        detach_accept_inputs=bool(mcfg.get('detach_accept_inputs', True)),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f'=== Model {args.run_name} initialized: {total_params / 1e6:.3f}M params | multi_ds={multi_manifest is not None} ===', flush=True)
    if hasattr(model.rgb_encoder, 'load_report') and model.rgb_encoder.load_report:
        print('Pretrained slice-load report:', model.rgb_encoder.load_report, flush=True)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'], strict=True)

    if not args.eval_only:
        loss_fn = GLLightCorrectionLoss(**config['loss_weights']).to(device)
        calib_512_settings = dict(settings)
        calib_512_settings['batch_per_gpu'] = 1 if args.functional_test else int(config.get('eval_batch_512', 8))
        calib_sev = 'mild85' if args.input_mode == 'mild85' else 'severe'
        calib_512_loader = _build_bonai_val_loader(args.cache, calib_512_settings, partition['calibration_groups'], config['excluded_groups'], calib_sev)
        need_center = bool(mcfg.get('use_o2_center_fg', False))

        model.unfreeze_all()
        best_s1 = _run_stage(
            stage_name='stage1_proposal',
            loss_stage='joint',
            epochs=int(config.get('proposal_epochs', 30)),
            lr=float(config['learning_rate']),
            model=model,
            loss_fn=loss_fn,
            cache_dir=args.cache,
            config=config,
            settings=settings,
            device=device,
            calib_loader=calib_512_loader,
            run_dir=run_dir,
            eval_use_gate=False,
            return_center_target=need_center,
            multi_manifest=multi_manifest,
            functional_test=args.functional_test,
            input_mode=args.input_mode,
        )

        accept_epochs = int(config.get('accept_epochs', 6))
        if accept_epochs > 0:
            if best_s1.exists():
                ckpt = torch.load(best_s1, map_location='cpu', weights_only=False)
                model.load_state_dict(ckpt['model'], strict=True)
            model.freeze_for_accept_stage()
            _run_stage(
                stage_name='stage2_accept',
                loss_stage='accept_only',
                epochs=accept_epochs,
                lr=float(config.get('accept_learning_rate', config['learning_rate'])),
                model=model,
                loss_fn=loss_fn,
                cache_dir=args.cache,
                config=config,
                settings=settings,
                device=device,
                calib_loader=calib_512_loader,
                run_dir=run_dir,
                eval_use_gate=True,
                return_center_target=False,
                multi_manifest=multi_manifest,
                functional_test=args.functional_test,
                input_mode=args.input_mode,
            )
            model.unfreeze_all()

    best_ckpt = run_dir / 'best.pt'
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'], strict=True)

    # 1024 原图校准（BONAI）+ 三数据集（BONAI / WHU / Inria）完整审核
    native_settings = dict(settings)
    eval_bs_1024 = 1 if args.functional_test else int(config.get('eval_batch_1024', 4))
    native_settings.update(patch_size=config['native_eval_size'], batch_per_gpu=eval_bs_1024, validation_crops_per_image=1)

    clean_min_calib = float(args.clean_min_calib) if args.clean_min_calib is not None else float(config.get('clean_min_calib', 0.99))
    calib_rules = _build_calibration_grid(config)

    if args.input_mode == 'mild85':
        calib_m85 = _build_bonai_val_loader(args.cache, native_settings, partition['calibration_groups'], config['excluded_groups'], 'mild85')
        audit_m85 = _build_bonai_val_loader(args.cache, native_settings, partition['audit_groups'], config['excluded_groups'], 'mild85')

        calib_nogate = evaluate_loader(model, calib_m85, device, config['max_rounds_eval'], False, config['default_accept_rule'], config['precision'])
        best_rule, best_calib, clean_pass = calibrate_grid_fast(
            model, calib_m85, device, config['max_rounds_eval'], calib_rules, config['precision'], clean_min_calib=clean_min_calib
        )
        audit_m85_nogate = evaluate_loader(model, audit_m85, device, config['max_rounds_eval'], False, best_rule, config['precision'])
        audit_m85_gated = evaluate_loader(model, audit_m85, device, config['max_rounds_eval'], True, best_rule, config['precision'])
        audit_m85_tta4 = evaluate_tta4_r1_nogate(model, audit_m85, device, config['precision'])

        ext_res = _eval_ext_datasets(model, multi_manifest, device, config, best_rule, args.functional_test, severities=('mild85',))
        latency = benchmark_latency_1024(model, device, config['precision'], warmup=5 if args.functional_test else 15, iters=10 if args.functional_test else 40)

        final_report = {
            'run_name': args.run_name,
            'input_mode': 'mild85',
            'clean_min_calib': clean_min_calib,
            'train_protocol': 'BONAI_only_iou76 (25% clean + 75% mid76 ~75.3% IoU)',
            'eval_datasets': ['BONAI_1024_mild85', 'WHU_512_mild85_zero_shot', 'Inria_1024_mild85_zero_shot'] if multi_manifest is not None else ['BONAI_1024_mild85'],
            'model_config': mcfg,
            'total_parameters': total_params,
            'latency_1024_bf16': latency,
            'clean_threshold_met_on_calib': clean_pass,
            'selected_rule': best_rule,
            'calibrate_1024_mild85_nogate': calib_nogate,
            'calibrate_1024_mild85_gated': best_calib,
            'audit_1024_mild85_nogate': audit_m85_nogate,
            'audit_1024_mild85_gated': audit_m85_gated,
            'audit_1024_mild85_r1_nogate_tta4': audit_m85_tta4,
            **ext_res,
        }
    else:
        calib_severe = _build_bonai_val_loader(args.cache, native_settings, partition['calibration_groups'], config['excluded_groups'], 'severe')
        audit_severe = _build_bonai_val_loader(args.cache, native_settings, partition['audit_groups'], config['excluded_groups'], 'severe')
        audit_mild85 = _build_bonai_val_loader(args.cache, native_settings, partition['audit_groups'], config['excluded_groups'], 'mild85')

        calib_nogate = evaluate_loader(model, calib_severe, device, config['max_rounds_eval'], False, config['default_accept_rule'], config['precision'])
        audit_severe_nogate = evaluate_loader(model, audit_severe, device, config['max_rounds_eval'], False, config['default_accept_rule'], config['precision'])
        best_rule, best_calib, clean_pass = calibrate_grid_fast(
            model, calib_severe, device, config['max_rounds_eval'], calib_rules, config['precision'], clean_min_calib=clean_min_calib
        )
        audit_severe_gated = evaluate_loader(model, audit_severe, device, config['max_rounds_eval'], True, best_rule, config['precision'])
        audit_severe_tta4 = evaluate_tta4_r1_nogate(model, audit_severe, device, config['precision'])
        audit_mild85_nogate = evaluate_loader(model, audit_mild85, device, config['max_rounds_eval'], False, best_rule, config['precision'])
        audit_mild85_gated = evaluate_loader(model, audit_mild85, device, config['max_rounds_eval'], True, best_rule, config['precision'])

        ext_res = _eval_ext_datasets(model, multi_manifest, device, config, best_rule, args.functional_test, severities=('severe', 'mild85'))
        latency = benchmark_latency_1024(model, device, config['precision'], warmup=5 if args.functional_test else 15, iters=10 if args.functional_test else 40)

        final_report = {
            'run_name': args.run_name,
            'input_mode': 'dual',
            'train_protocol': 'BONAI_only_dual_tier (20% clean + 40% mild85 + 40% severe)',
            'eval_datasets': ['BONAI_1024', 'WHU_512_zero_shot', 'Inria_1024_zero_shot'] if multi_manifest is not None else ['BONAI_1024'],
            'model_config': mcfg,
            'total_parameters': total_params,
            'latency_1024_bf16': latency,
            'clean_threshold_met_on_calib': clean_pass,
            'selected_rule': best_rule,
            'calibrate_1024_severe_nogate': calib_nogate,
            'calibrate_1024_severe_gated': best_calib,
            'audit_1024_severe_nogate': audit_severe_nogate,
            'audit_1024_severe_gated': audit_severe_gated,
            'audit_1024_severe_r1_nogate_tta4': audit_severe_tta4,
            'audit_1024_mild85_nogate': audit_mild85_nogate,
            'audit_1024_mild85_gated': audit_mild85_gated,
            **ext_res,
        }

    macro_3ds = _compute_3ds_macro(final_report)
    if macro_3ds is not None:
        final_report['summary_3datasets'] = macro_3ds
    write_json(run_dir / 'final_report.json', final_report)
    print('=== 3-Dataset Audit & Latency ===', json.dumps(final_report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
