"""OverLoCK-T + 冻结 DINOv3-ViT-S/16 纯 ~85% 输入交并比单卡训练、高速 1024 校准与三数据集（BONAI/WHU/Inria）评测脚本。

严格遵守：
1. 训练仅用 BONAI 公开训练集（2412 张，排除运动场组，官方 300 测试集零读取），输入交并比仅采用 ~85% 轻中度错标（80%）+ 未改坏原标（20%），不再混入 ~54.5% 重度错标；
2. 冻结 DINOv3-ViT-S/16 全程 eval() + no_grad()，绝不解冻或修改权重；
3. O1/O2/O3 漏标发现通路不设前置保守防御限制；O4 仅在阶段 2 动作解耦接受头与校准期生效；
4. 评测覆盖 BONAI（1024）+ WHU（512 零样本）+ Inria（1024 零样本）三数据集的纯 ~85% 输入交并比档 + RTX 3090 1024 BF16 延迟。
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
from torch.utils.data import DataLoader, Subset

MODULE_DIR = Path(__file__).resolve().parent
CODE_DIR = MODULE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / 'region_guard') not in sys.path:
    sys.path.insert(0, str(CODE_DIR / 'region_guard'))

if importlib.util.find_spec('segmentation_models_pytorch') is None:
    sys.modules['segmentation_models_pytorch'] = types.ModuleType('segmentation_models_pytorch')

from light_correction.mild_corrupt import DualTierRoofEpisodes, collate_lite_episodes
from overlock_dino_correction.datasets_multi import DualTierMixedTrainEpisodes, ExternalRoofEvalDataset
from overlock_dino_correction.losses import OverLoCKDinoLoss
from overlock_dino_correction.model import (
    DEFAULT_ACCEPT_RULE,
    OverLoCKDinoCorrector,
    accept_permission,
    pad_to_multiple,
    run_episode,
    unpad_tensor,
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

CALIBRATION_GRID_O4 = [
    {'add_minimum': a, 'birth_minimum': b, 'erase_minimum': e, 'margin': m}
    for a in (0.50, 0.65)
    for b in (0.40, 0.55, 0.70)
    for e in (0.45, 0.60, 0.75)
    for m in (0.03, 0.08)
]


def _empty_counts() -> dict[str, int]:
    return {k: 0 for k in COUNT_KEYS}


def _add_counts(acc: dict[str, int], item: dict[str, int]) -> None:
    for k in COUNT_KEYS:
        acc[k] += int(item[k])


def _fast_iou_update(acc: list[int], pred: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> None:
    """仅累计 tp/fp/fn（用于 init / round1 / rgb_only 的交并比统计，避免重复跑 2px 边界距离变换）。"""
    acc[0] += int((pred & ref & valid).sum())
    acc[1] += int((pred & (~ref) & valid).sum())
    acc[2] += int(((~pred) & ref & valid).sum())


def _iou_from_tpfpfn(slot: list[int]) -> float:
    denom = slot[0] + slot[1] + slot[2]
    return (slot[0] / denom) if denom > 0 else 0.0


def _make_loader(dataset, batch_size: int, workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_lite_episodes,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def _summarize_totals(
    totals_init: dict[str, list[int]],
    totals_r1: dict[str, list[int]],
    totals_fin: dict[str, dict[str, int]],
    rgb_tpfpfn: list[int],
) -> dict:
    by_mode = {}
    corr_init, corr_r1, corr_fin, corr_bf1 = [], [], [], []
    tot_rep = tot_dmg = tot_chg = 0
    for mode in sorted(totals_fin):
        c_fin = totals_fin[mode]
        sf = summarize(c_fin)
        ii = _iou_from_tpfpfn(totals_init[mode])
        i1 = _iou_from_tpfpfn(totals_r1[mode])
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
    rgb_iou = _iou_from_tpfpfn(rgb_tpfpfn)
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
    model: OverLoCKDinoCorrector,
    loader: DataLoader,
    device: torch.device,
    rounds: int,
    use_accept_gate: bool,
    rule: dict[str, float],
    precision: str,
) -> dict:
    model.eval()
    totals_init: dict[str, list[int]] = {}
    totals_r1: dict[str, list[int]] = {}
    totals_fin: dict[str, dict[str, int]] = {}
    rgb_tpfpfn = [0, 0, 0]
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
            res = run_episode(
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
            _fast_iou_update(rgb_tpfpfn, rgb_np_b[i], ref_np_b[i], val_np_b[i])
            _fast_iou_update(totals_init.setdefault(mode, [0, 0, 0]), init_np_b[i], ref_np_b[i], val_np_b[i])
            _fast_iou_update(totals_r1.setdefault(mode, [0, 0, 0]), r1_np_b[i], ref_np_b[i], val_np_b[i])
            _add_counts(totals_fin.setdefault(mode, _empty_counts()), counts(init_np_b[i], fin_np_b[i], ref_np_b[i], val_np_b[i]))

    return _summarize_totals(totals_init, totals_r1, totals_fin, rgb_tpfpfn)


def _bucket_macro_and_clean(bucket: dict[str, list[int]]) -> tuple[float, float]:
    corr_ious = []
    clean_iou = 0.0
    for mode, (tp, fp, fn) in bucket.items():
        denom = tp + fp + fn
        iou = (tp / denom) if denom > 0 else 1.0
        if mode == 'clean':
            clean_iou = iou
        else:
            corr_ious.append(iou)
    macro_fin = sum(corr_ious) / len(corr_ious) if corr_ious else 0.0
    return macro_fin, clean_iou


@torch.no_grad()
def _accumulate_grid_iou(
    model: OverLoCKDinoCorrector,
    loader: DataLoader,
    device: torch.device,
    rounds: int,
    rules: list[dict[str, float]],
    precision: str,
) -> list[dict[str, list[int]]]:
    """对给定候选规则列表执行一次 encode_rgb + 第 1 轮缓存的向量化交并比统计。"""
    model.eval()
    per_rule_iou: list[dict[str, list[int]]] = [{} for _ in rules]
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if device.type == 'cuda' and precision == 'bfloat16'
        else nullcontext()
    )
    for batch in loader:
        batch = materialize_batch(batch)
        rgb = batch['rgb'].to(device)
        initial = batch['initial'].to(device)
        ref_t = (batch['reference'][:, 0].to(device) >= 0.5)
        val_t = (batch['valid'][:, 0].to(device) > 0.5)
        modes = batch['mode']

        rgb_pad, pad_hw = pad_to_multiple(rgb, 32)
        cur_pad, _ = pad_to_multiple(initial, 32)
        zero_hist = torch.zeros_like(cur_pad)

        with amp_ctx:
            cache = model.encode_rgb(rgb_pad)
            step1 = model.step_with_cached_rgb(cache, cur_pad, zero_hist)

        cand1 = step1['candidate']
        acc1 = step1['accept_logits']
        dp1 = step1.get('dist_prior')

        for r_idx, rule in enumerate(rules):
            with amp_ctx:
                allowed1 = accept_permission(cur_pad, cand1, acc1, rule, dist_prior=dp1)
                after1 = torch.where(allowed1, cand1, cur_pad)
                cur_r = after1
                hist_r = after1 - cur_pad
                for _ in range(1, rounds):
                    if float(hist_r.abs().max().item()) < 1e-3:
                        break
                    out_k = model.step_with_cached_rgb(cache, cur_r, hist_r)
                    allowed_k = accept_permission(
                        cur_r,
                        out_k['candidate'],
                        out_k['accept_logits'],
                        rule,
                        dist_prior=out_k.get('dist_prior'),
                    )
                    after_k = torch.where(allowed_k, out_k['candidate'], cur_r)
                    hist_r = after_k - cur_r
                    cur_r = after_k
                fin_pred = (unpad_tensor(cur_r, pad_hw)[:, 0] >= 0.5)

            tp_b = (fin_pred & ref_t & val_t).flatten(1).sum(dim=1).tolist()
            fp_b = (fin_pred & (~ref_t) & val_t).flatten(1).sum(dim=1).tolist()
            fn_b = ((~fin_pred) & ref_t & val_t).flatten(1).sum(dim=1).tolist()
            bucket = per_rule_iou[r_idx]
            for i, mode in enumerate(modes):
                slot = bucket.setdefault(mode, [0, 0, 0])
                slot[0] += int(tp_b[i])
                slot[1] += int(fp_b[i])
                slot[2] += int(fn_b[i])
    return per_rule_iou


@torch.no_grad()
def calibrate_grid_fast(
    model: OverLoCKDinoCorrector,
    loader: DataLoader,
    device: torch.device,
    rounds: int,
    rules: list[dict[str, float]],
    precision: str,
    stage2_topk: int = 6,
) -> tuple[dict[str, float], dict, bool]:
    """两段式高速网格校准：
    1) 当规则数 > stage2_topk 且 rounds > 1 时，先零额外前向做全量规则第 1 轮精确初筛（取 Top-K 含 clean>=0.99 优先与兜底）；
    2) 再对 Top-K 候选执行完整多轮精确复核，避免对 18/36 组规则重复跑满 1024 第 2 轮（提速 >5x）。
    """
    cand_rules = list(rules)
    if rounds > 1 and len(cand_rules) > stage2_topk:
        r1_buckets = _accumulate_grid_iou(model, loader, device, 1, cand_rules, precision)
        scored = []
        for idx, (rule, bucket) in enumerate(zip(cand_rules, r1_buckets)):
            macro, clean = _bucket_macro_and_clean(bucket)
            scored.append((idx, rule, macro, clean, 0.5 * macro + 0.5 * clean))
        passing = sorted([s for s in scored if s[3] >= 0.99], key=lambda x: x[2], reverse=True)
        fallback = sorted(scored, key=lambda x: x[4], reverse=True)
        picked_ids: list[int] = []
        for s in passing[: max(stage2_topk - 2, 1)] + fallback:
            if s[0] not in picked_ids:
                picked_ids.append(s[0])
            if len(picked_ids) >= stage2_topk:
                break
        cand_rules = [cand_rules[i] for i in picked_ids]

    per_rule_iou = _accumulate_grid_iou(model, loader, device, rounds, cand_rules, precision)
    best_rule = cand_rules[0]
    best_macro = -1.0
    clean_pass = False
    fallback_rule = cand_rules[0]
    fallback_score = -1.0
    for rule, bucket in zip(cand_rules, per_rule_iou):
        macro_fin, clean_iou = _bucket_macro_and_clean(bucket)
        sel_score = 0.5 * macro_fin + 0.5 * clean_iou
        if sel_score > fallback_score:
            fallback_score = sel_score
            fallback_rule = rule
        if clean_iou >= 0.99 and macro_fin > best_macro:
            best_macro = macro_fin
            best_rule = rule
            clean_pass = True

    chosen_rule = best_rule if clean_pass else fallback_rule
    chosen_res = evaluate_loader(model, loader, device, rounds, True, chosen_rule, precision)
    return chosen_rule, chosen_res, clean_pass


@torch.no_grad()
def evaluate_tta4_r1_nogate(
    model: OverLoCKDinoCorrector,
    loader: DataLoader,
    device: torch.device,
    precision: str,
) -> dict:
    model.eval()
    transforms = (
        (lambda x: x, lambda x: x),
        (lambda x: torch.flip(x, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
        (lambda x: torch.flip(x, dims=[-2]), lambda x: torch.flip(x, dims=[-2])),
        (lambda x: torch.flip(x, dims=[-2, -1]), lambda x: torch.flip(x, dims=[-2, -1])),
    )
    totals_init: dict[str, list[int]] = {}
    totals_r1: dict[str, list[int]] = {}
    totals_fin: dict[str, dict[str, int]] = {}
    rgb_tpfpfn = [0, 0, 0]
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
            _fast_iou_update(rgb_tpfpfn, rgb_avg[i], ref_np_b[i], val_np_b[i])
            _fast_iou_update(totals_init.setdefault(mode, [0, 0, 0]), init_np_b[i], ref_np_b[i], val_np_b[i])
            _fast_iou_update(totals_r1.setdefault(mode, [0, 0, 0]), p_avg[i], ref_np_b[i], val_np_b[i])
            _add_counts(totals_fin.setdefault(mode, _empty_counts()), counts(init_np_b[i], p_avg[i], ref_np_b[i], val_np_b[i]))
    return _summarize_totals(totals_init, totals_r1, totals_fin, rgb_tpfpfn)


@torch.no_grad()
def benchmark_latency_1024(
    model: OverLoCKDinoCorrector,
    device: torch.device,
    precision: str,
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
                _ = run_episode(model, rgb, init, rounds=rounds, use_accept_gate=True, early_stop_tol=0.0)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with amp_ctx:
                _ = run_episode(model, rgb, init, rounds=rounds, use_accept_gate=True, early_stop_tol=0.0)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        out[f'round{rounds}_median_ms'] = round(statistics.median(times_ms), 2)
        out[f'round{rounds}_mean_ms'] = round(sum(times_ms) / len(times_ms), 2)
        if device.type == 'cuda':
            out[f'round{rounds}_peak_vram_mib'] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
    return out


def _run_stage(
    stage_name: str,
    loss_stage: str,
    epochs: int,
    lr: float,
    model: OverLoCKDinoCorrector,
    loss_fn: OverLoCKDinoLoss,
    cache_dir: str,
    config: dict,
    settings: dict,
    device: torch.device,
    calib_mild85_loader: DataLoader,
    run_dir: Path,
    eval_use_gate: bool,
    return_center_target: bool,
    max_train_batches: int = 0,
) -> Path:
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=config['weight_decay'])
    tmix = config.get('train_mix', {'clean_prob': 0.20, 'mild85_prob': 0.80, 'severe_prob': 0.0})
    sample_ds = DualTierMixedTrainEpisodes(
        cache=cache_dir,
        project_root=PROJECT_ROOT,
        settings=settings,
        corrupt_severe_fn=corrupt_severe_fn,
        epoch=0,
        clean_prob=float(tmix['clean_prob']),
        mild85_prob=float(tmix['mild85_prob']),
        severe_prob=float(tmix['severe_prob']),
        excluded_groups=config['excluded_groups'],
        return_center_target=return_center_target,
    )
    batches = math.ceil(len(sample_ds) / settings['batch_per_gpu'])
    if max_train_batches > 0:
        batches = min(batches, max_train_batches)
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
    best_score = -1.0
    no_improve = 0
    best_path = run_dir / f'best_{stage_name}.pt'
    hist_path = run_dir / 'history.jsonl'

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        ds = DualTierMixedTrainEpisodes(
            cache=cache_dir,
            project_root=PROJECT_ROOT,
            settings=settings,
            corrupt_severe_fn=corrupt_severe_fn,
            epoch=epoch - 1,
            clean_prob=float(tmix['clean_prob']),
            mild85_prob=float(tmix['mild85_prob']),
            severe_prob=float(tmix['severe_prob']),
            excluded_groups=config['excluded_groups'],
            return_center_target=return_center_target,
        )
        loader = _make_loader(ds, settings['batch_per_gpu'], settings['workers_per_gpu'], shuffle=True)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(loader, start=1):
            if max_train_batches > 0 and step_idx > max_train_batches:
                break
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
                loss_scaled = loss / accum

            loss_scaled.backward()
            loss_acc += float(loss.detach().item())
            n_batches += 1

            is_last = (step_idx == len(loader)) or (max_train_batches > 0 and step_idx == max_train_batches)
            if step_idx % accum == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(trainable, config['gradient_clip'])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_m85 = evaluate_loader(
            model,
            calib_mild85_loader,
            device,
            rounds=config['max_rounds_eval'],
            use_accept_gate=eval_use_gate,
            rule=config['default_accept_rule'],
            precision=config['precision'],
        )
        elapsed = time.time() - t0
        m85_iou = float(val_m85['final_corrupted_macro_iou'])
        clean_iou = float(val_m85['clean_iou'])
        score = float(val_m85['selection_score'])
        rec = {
            'stage': stage_name,
            'epoch': epoch,
            'train_loss': round(loss_acc / max(n_batches, 1), 5),
            'mild85_corrupted_iou': m85_iou,
            'mild85_gain_pp': val_m85['corrupted_gain_pp'],
            'clean_iou': clean_iou,
            'rgb_only_iou': val_m85['rgb_only_iou'],
            'missing_mild85_iou': val_m85['by_mode'].get('missing', {}).get('final_iou', 0.0),
            'shift_mild85_iou': val_m85['by_mode'].get('shift', {}).get('final_iou', 0.0),
            'boundary_f1_2px': val_m85['final_corrupted_boundary_f1_2px'],
            'selection_score': score,
            'elapsed_sec': round(elapsed, 2),
        }
        with hist_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(
            f'[{stage_name} {epoch}/{epochs}] loss={rec["train_loss"]:.4f} '
            f'm85={m85_iou:.4f} ({rec["mild85_gain_pp"]:+.2f}pp) '
            f'miss={rec["missing_mild85_iou"]:.4f} shift={rec["shift_mild85_iou"]:.4f} '
            f'clean={clean_iou:.4f} rgb={rec["rgb_only_iou"]:.4f} '
            f'score={score:.4f} ({elapsed:.1f}s)',
            flush=True,
        )

        if score > best_score + min_delta:
            best_score = score
            no_improve = 0
            ckpt_obj = {'model': model.state_dict(), 'config': config, 'epoch': epoch, 'score': score}
            atomic_checkpoint(best_path, ckpt_obj)
            atomic_checkpoint(run_dir / 'best.pt', ckpt_obj)
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f'[{stage_name}] 连续 {no_improve} 轮未提升 (best={best_score:.4f})，触发早停。', flush=True)
                break

    return best_path


def _build_val_loader(
    cache_dir: str,
    settings: dict,
    groups: list[str],
    excluded: list[str],
    severity: str = 'mild85',
    include_clean: bool = True,
    max_episodes: int = 0,
    batch_size_override: int = 0,
) -> DataLoader:
    ds = DualTierRoofEpisodes(
        cache=cache_dir,
        project_root=PROJECT_ROOT,
        split='validation',
        settings=settings,
        corrupt_severe_fn=corrupt_severe_fn,
        training=False,
        include_clean=include_clean,
        severity=severity,
        excluded_groups=excluded,
        allowed_groups=set(groups),
        return_center_target=False,
    )
    if max_episodes > 0 and len(ds) > max_episodes:
        ds = Subset(ds, list(range(max_episodes)))
    bs = batch_size_override if batch_size_override > 0 else settings['batch_per_gpu']
    return _make_loader(ds, batch_size=bs, workers=settings['workers_per_gpu'], shuffle=False)


def _eval_external_dataset_mild85(
    model: OverLoCKDinoCorrector,
    dataset_name: str,
    root_dir: str,
    device: torch.device,
    rounds: int,
    best_rule: dict[str, float],
    precision: str,
    workers: int,
    max_samples: int,
    batch_size: int = 1,
) -> dict:
    ds = ExternalRoofEvalDataset(
        dataset_name=dataset_name,
        root_dir=root_dir,
        corrupt_severe_fn=corrupt_severe_fn,
        severity='mild85',
        seed=20261203,
        max_samples=max_samples,
    )
    if len(ds) == 0:
        print(f'[WARN] 外部数据集 {dataset_name} (mild85) 在 {root_dir} 未找到样本，跳过。', flush=True)
        return {}
    loader = _make_loader(ds, batch_size=batch_size, workers=workers, shuffle=False)
    nogate = evaluate_loader(model, loader, device, rounds, False, best_rule, precision)
    gated = evaluate_loader(model, loader, device, rounds, True, best_rule, precision)
    print(
        f'[{dataset_name.upper()} mild85] samples={len(ds.entries)} '
        f'init={nogate["initial_corrupted_macro_iou"]:.4f} '
        f'nogate={nogate["final_corrupted_macro_iou"]:.4f} ({nogate["corrupted_gain_pp"]:+.2f}pp) '
        f'gated={gated["final_corrupted_macro_iou"]:.4f} ({gated["corrupted_gain_pp"]:+.2f}pp) '
        f'clean_gated={gated["clean_iou"]:.4f}',
        flush=True,
    )
    return {'mild85_nogate': nogate, 'mild85_gated': gated}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--overlock-pretrained', default=None)
    parser.add_argument('--overlock-vendor-dir', default=None)
    parser.add_argument('--dino-weight', default=None)
    parser.add_argument('--whu-root', default=None)
    parser.add_argument('--inria-root', default=None)
    parser.add_argument('--whu-max-samples', type=int, default=200)
    parser.add_argument('--inria-max-samples', type=int, default=100)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--functional-test', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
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
    ovl_vendor = args.overlock_vendor_dir or os.environ.get('OVERLOCK_VENDOR_DIR') or mcfg.get('overlock_vendor_dir')
    ovl_pre = None if args.checkpoint else (args.overlock_pretrained or os.environ.get('OVERLOCK_PRETRAINED_FILE') or mcfg.get('overlock_pretrained_file'))
    dino_w = None if args.checkpoint else (args.dino_weight or os.environ.get('DINOV3_WEIGHT_FILE') or mcfg.get('dino_weight_file'))

    model = OverLoCKDinoCorrector(
        encoder_name=mcfg.get('encoder_name', 'overlock_t'),
        overlock_vendor_dir=ovl_vendor,
        overlock_pretrained_file=ovl_pre,
        use_dino=bool(mcfg.get('use_dino', True)),
        dino_weight_file=dino_w,
        dino_embed_dim=int(mcfg.get('dino_embed_dim', 384)),
        dino_depth=int(mcfg.get('dino_depth', 12)),
        dino_num_heads=int(mcfg.get('dino_num_heads', 6)),
        use_o1_birth=bool(mcfg.get('use_o1_birth', False)),
        use_o2_center=bool(mcfg.get('use_o2_center', False)),
        use_o3_prototype=bool(mcfg.get('use_o3_prototype', False)),
        use_h1_detail=bool(mcfg.get('use_h1_detail', False)),
        use_o4_decoupled_accept=bool(mcfg.get('use_o4_decoupled_accept', False)),
        logit_scale=float(mcfg.get('logit_scale', 8.0)),
        detach_accept_inputs=bool(mcfg.get('detach_accept_inputs', True)),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_dino_params = (
        sum(p.numel() for p in model.dino_adapter.parameters()) if model.dino_adapter is not None else 0
    )
    print(
        f'=== Model {args.run_name}: total={total_params / 1e6:.3f}M '
        f'trainable={trainable_params / 1e6:.3f}M frozen_dino={frozen_dino_params / 1e6:.3f}M ===',
        flush=True,
    )

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'], strict=True)

    smoke_val_limit = 10 if args.functional_test else 0
    if not args.eval_only:
        loss_fn = OverLoCKDinoLoss(**config['loss_weights']).to(device)
        calib_512_mild85 = _build_val_loader(
            args.cache,
            settings,
            partition['calibration_groups'],
            config['excluded_groups'],
            severity='mild85',
            include_clean=True,
            max_episodes=smoke_val_limit,
            batch_size_override=4,
        )
        need_center = bool(mcfg.get('use_o2_center', False))
        prop_epochs = 1 if args.functional_test else int(config.get('proposal_epochs', 30))
        acc_epochs = 1 if args.functional_test else int(config.get('accept_epochs', 6))
        max_batches = 4 if args.functional_test else 0

        model.unfreeze_all()
        best_s1 = _run_stage(
            stage_name='stage1_proposal',
            loss_stage='joint',
            epochs=prop_epochs,
            lr=float(config['learning_rate']),
            model=model,
            loss_fn=loss_fn,
            cache_dir=args.cache,
            config=config,
            settings=settings,
            device=device,
            calib_mild85_loader=calib_512_mild85,
            run_dir=run_dir,
            eval_use_gate=False,
            return_center_target=need_center,
            max_train_batches=max_batches,
        )

        if acc_epochs > 0:
            if best_s1.exists():
                ckpt = torch.load(best_s1, map_location='cpu', weights_only=False)
                model.load_state_dict(ckpt['model'], strict=True)
            model.freeze_for_accept_stage()
            _run_stage(
                stage_name='stage2_accept',
                loss_stage='accept_only',
                epochs=acc_epochs,
                lr=float(config.get('accept_learning_rate', config['learning_rate'])),
                model=model,
                loss_fn=loss_fn,
                cache_dir=args.cache,
                config=config,
                settings=settings,
                device=device,
                calib_mild85_loader=calib_512_mild85,
                run_dir=run_dir,
                eval_use_gate=True,
                return_center_target=False,
                max_train_batches=max_batches,
            )
            model.unfreeze_all()

    best_ckpt = run_dir / 'best.pt'
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'], strict=True)

    # 1. BONAI 1024 原图纯 ~85% 校准 + 全量审核 + TTA4
    native_settings = dict(settings)
    native_settings.update(patch_size=config['native_eval_size'], batch_per_gpu=1, validation_crops_per_image=1)
    calib_mild85 = _build_val_loader(args.cache, native_settings, partition['calibration_groups'], config['excluded_groups'], 'mild85', include_clean=True, max_episodes=smoke_val_limit)
    audit_mild85 = _build_val_loader(args.cache, native_settings, partition['audit_groups'], config['excluded_groups'], 'mild85', include_clean=True, max_episodes=smoke_val_limit)

    cal_grid = CALIBRATION_GRID_O4 if model.use_o4_decoupled_accept else CALIBRATION_GRID
    t_cal = time.time()
    best_rule, best_calib_m85, clean_pass = calibrate_grid_fast(
        model, calib_mild85, device, config['max_rounds_eval'], cal_grid, config['precision'], stage2_topk=6
    )
    print(f'[CALIB mild85] rule={best_rule} clean_pass={clean_pass} m85={best_calib_m85["final_corrupted_macro_iou"]:.4f} clean={best_calib_m85["clean_iou"]:.4f} ({time.time() - t_cal:.1f}s)', flush=True)

    audit_mild85_nogate = evaluate_loader(model, audit_mild85, device, config['max_rounds_eval'], False, best_rule, config['precision'])
    audit_mild85_gated = evaluate_loader(model, audit_mild85, device, config['max_rounds_eval'], True, best_rule, config['precision'])
    audit_mild85_tta4 = evaluate_tta4_r1_nogate(model, audit_mild85, device, config['precision'])
    print(
        f'[BONAI 1024 mild85] init={audit_mild85_nogate["initial_corrupted_macro_iou"]:.4f} '
        f'nogate={audit_mild85_nogate["final_corrupted_macro_iou"]:.4f} ({audit_mild85_nogate["corrupted_gain_pp"]:+.2f}pp) '
        f'gated={audit_mild85_gated["final_corrupted_macro_iou"]:.4f} ({audit_mild85_gated["corrupted_gain_pp"]:+.2f}pp) '
        f'tta4={audit_mild85_tta4["final_corrupted_macro_iou"]:.4f} '
        f'clean_g={audit_mild85_gated["clean_iou"]:.4f} rgb={audit_mild85_nogate["rgb_only_iou"]:.4f}',
        flush=True,
    )

    # 2. WHU test & Inria 5-city val 零样本纯 ~85% 测试
    whu_res = None
    if args.whu_root and Path(args.whu_root).exists():
        whu_res = _eval_external_dataset_mild85(
            model,
            dataset_name='whu',
            root_dir=args.whu_root,
            device=device,
            rounds=config['max_rounds_eval'],
            best_rule=best_rule,
            precision=config['precision'],
            workers=config['workers_per_gpu'],
            max_samples=4 if args.functional_test else args.whu_max_samples,
            batch_size=2,
        )

    inria_res = None
    if args.inria_root and Path(args.inria_root).exists():
        inria_res = _eval_external_dataset_mild85(
            model,
            dataset_name='inria',
            root_dir=args.inria_root,
            device=device,
            rounds=config['max_rounds_eval'],
            best_rule=best_rule,
            precision=config['precision'],
            workers=config['workers_per_gpu'],
            max_samples=4 if args.functional_test else args.inria_max_samples,
            batch_size=1,
        )

    # 3. RTX 3090 1024 同步延迟基准
    latency = benchmark_latency_1024(
        model,
        device,
        config['precision'],
        warmup=3 if args.functional_test else 10,
        iters=5 if args.functional_test else 30,
    )

    final_report = {
        'run_name': args.run_name,
        'train_protocol': {
            'dataset': 'BONAI_train_only_2412',
            'input_iou_regime': 'mild85_only (~85% corrupted + 20% clean)',
            'train_mix': config.get('train_mix', {'clean_prob': 0.20, 'mild85_prob': 0.80, 'severe_prob': 0.0}),
            'calibration': 'BONAI_calib_1024_mild85_twostage',
            'zero_shot_external_tests': ['WHU_test_512_mild85', 'Inria_5city_val_1024_mild85'],
        },
        'model_config': mcfg,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'frozen_dino_parameters': frozen_dino_params,
        'latency_1024_bf16': latency,
        'clean_threshold_met_on_calib': clean_pass,
        'selected_rule': best_rule,
        'calibrate_1024_mild85_gated': best_calib_m85,
        'audit_1024_mild85_nogate': audit_mild85_nogate,
        'audit_1024_mild85_gated': audit_mild85_gated,
        'audit_1024_mild85_r1_nogate_tta4': audit_mild85_tta4,
        'external_whu_512': whu_res,
        'external_inria_1024': inria_res,
    }
    write_json(run_dir / 'final_report.json', final_report)
    print('=== Final 3-Dataset Pure-85% Audit & Latency ===', json.dumps(final_report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
