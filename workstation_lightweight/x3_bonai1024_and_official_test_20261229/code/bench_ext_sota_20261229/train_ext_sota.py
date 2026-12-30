"""Unified Native BONAI 1024x1024 Trainer for Extended Paper Baselines & SOTA.

Trains on pure native BONAI 1024x1024 (`development_train` 2,412 imgs, zero external dilution),
calibrates on `calibration_groups` (288 imgs, `clean_min_calib=0.983`), and audits on `audit_groups`
(288 imgs, 1,440 eps), outputting `best.pt` + `final_report.json` with `selected_prob_rule` directly
compatible with `eval_official_test_suite.py` (16-model official BONAI test evaluator).

Supported models:
- `raw_hrnet_w18`: Native HRNet-W18 (X3's exact backbone) + plain late-fusion U-Net
- `sota_pointrend`: PointRend (CVPR 2020)
- `sota_segfix`: SegFix (ECCV 2020)
- `sota_bpr`: BPR (CVPR 2021)
- `sota_masktransfiner`: MaskTransfiner (CVPR 2022)
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.machinery
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from models_ext_sota import build_ext_sota_model


def _apply_prob_rule(prior: torch.Tensor, prob: torch.Tensor, add_th: float, erase_th: float) -> torch.Tensor:
    is_fg = prior >= 0.5
    pred_add = (~is_fg) & (prob >= add_th)
    pred_keep = is_fg & (prob >= erase_th)
    return (pred_add | pred_keep).float()


@torch.no_grad()
def _stream_eval_prob_rules(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    rules: dict[str, tuple[float, float]],
    eval_rgb_only: bool = False,
) -> dict[str, dict]:
    from light_correction.train_lite import _add_counts, _empty_counts, _summarize_totals, counts

    model.eval()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    all_totals: dict[str, dict[str, list[dict[str, int]]]] = {rk: {} for rk in rules}
    rgb_totals = _empty_counts()

    for batch in loader:
        rgb = torch.as_tensor(batch['rgb'], device=device, dtype=torch.float32)
        ini = torch.as_tensor(batch['initial'], device=device, dtype=torch.float32)
        ref = torch.as_tensor(batch['reference'], dtype=torch.float32)
        val = torch.as_tensor(batch['valid'], dtype=torch.float32)
        modes = list(batch['mode'])

        with amp:
            prob = model.predict_prob(rgb, ini).detach().float().cpu()
        ini_cpu = ini.cpu()

        clean_idxs = []
        for i, mode in enumerate(modes):
            ini_np = (ini_cpu[i, 0] >= 0.5).numpy()
            ref_np = (ref[i, 0] >= 0.5).numpy()
            val_np = (val[i, 0] > 0.5).numpy()
            c_ini = counts(ini_np, ini_np, ref_np, val_np)
            for rk, (add_th, era_th) in rules.items():
                p_mask = (_apply_prob_rule(ini_cpu[i : i + 1], prob[i : i + 1], add_th, era_th)[0, 0] >= 0.5).numpy()
                c_p = counts(ini_np, p_mask, ref_np, val_np)
                slot = all_totals[rk].setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
                _add_counts(slot[0], c_ini)
                _add_counts(slot[1], c_p)
                _add_counts(slot[2], c_p)
            if eval_rgb_only and mode == 'clean':
                clean_idxs.append(i)

        if eval_rgb_only and clean_idxs:
            rgb_cl = rgb[clean_idxs]
            zeros = torch.zeros((len(clean_idxs), 1, rgb_cl.shape[-2], rgb_cl.shape[-1]), device=device, dtype=torch.float32)
            with amp:
                p_rgb = model.predict_prob(rgb_cl, zeros).detach().float().cpu()
            for j, i in enumerate(clean_idxs):
                ini_np = (ini_cpu[i, 0] >= 0.5).numpy()
                ref_np = (ref[i, 0] >= 0.5).numpy()
                val_np = (val[i, 0] > 0.5).numpy()
                _add_counts(rgb_totals, counts(ini_np, (p_rgb[j, 0] >= 0.5).numpy(), ref_np, val_np))

    return {rk: _summarize_totals(all_totals[rk], rgb_totals) for rk in rules}


@torch.no_grad()
def _stream_calibrate_prob_rule(model: torch.nn.Module, loader, device: torch.device, clean_min: float = 0.983) -> tuple[dict[str, float], bool]:
    """Zero-RAM bit-exact 2-action (add_th, erase_th) threshold grid search on calibration split."""
    add_grid = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
    era_grid = (0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05)

    model.eval()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    # For each mode: track fg(keep) counts per erase_th and bg(add) counts per add_th
    stats: dict[str, dict] = {}
    for batch in loader:
        rgb = torch.as_tensor(batch['rgb'], device=device, dtype=torch.float32)
        ini = torch.as_tensor(batch['initial'], device=device, dtype=torch.float32)
        ref = torch.as_tensor(batch['reference'], dtype=torch.float32) >= 0.5
        val = torch.as_tensor(batch['valid'], dtype=torch.float32) > 0.5
        modes = list(batch['mode'])

        with amp:
            prob = model.predict_prob(rgb, ini).detach().float().cpu()
        ini_fg = ini.cpu() >= 0.5

        for i, mode in enumerate(modes):
            st = stats.setdefault(mode, {
                'ref_sum': 0,
                'add_tp': [0] * len(add_grid),
                'add_fp': [0] * len(add_grid),
                'keep_tp': [0] * len(era_grid),
                'keep_fp': [0] * len(era_grid),
            })
            v = val[i, 0]
            g = ref[i, 0] & v
            st['ref_sum'] += int(g.sum().item())
            fg = ini_fg[i, 0] & v
            bg = (~ini_fg[i, 0]) & v
            p = prob[i, 0]
            fg_g = fg & g
            fg_ng = fg & (~g)
            bg_g = bg & g
            bg_ng = bg & (~g)
            for ia, ath in enumerate(add_grid):
                sel = p >= ath
                st['add_tp'][ia] += int((sel & bg_g).sum().item())
                st['add_fp'][ia] += int((sel & bg_ng).sum().item())
            for ie, eth in enumerate(era_grid):
                sel = p >= eth
                st['keep_tp'][ie] += int((sel & fg_g).sum().item())
                st['keep_fp'][ie] += int((sel & fg_ng).sum().item())

    corr_modes = [m for m in stats.keys() if m != 'clean']
    best_rule = {'add_th': 0.50, 'erase_th': 0.50}
    best_pass = False
    best_key = (-1, -1.0, -1.0)

    for ia, ath in enumerate(add_grid):
        for ie, eth in enumerate(era_grid):
            cln = stats.get('clean')
            if cln:
                tp = cln['add_tp'][ia] + cln['keep_tp'][ie]
                fp = cln['add_fp'][ia] + cln['keep_fp'][ie]
                cln_iou = tp / max(1, cln['ref_sum'] + fp)
            else:
                cln_iou = 1.0
            m_ious = []
            for m in corr_modes:
                s = stats[m]
                tp = s['add_tp'][ia] + s['keep_tp'][ie]
                fp = s['add_fp'][ia] + s['keep_fp'][ie]
                m_ious.append(tp / max(1, s['ref_sum'] + fp))
            cor_iou = sum(m_ious) / max(1, len(m_ious))
            ok = cln_iou >= clean_min
            key = (1 if ok else 0, cor_iou, cln_iou)
            if key > best_key:
                best_key = key
                best_pass = ok
                best_rule = {'add_th': ath, 'erase_th': eth}

    return best_rule, best_pass


def main() -> None:
    parser = argparse.ArgumentParser(description='Extended Raw HRNet-W18 & SOTA Native BONAI 1024 Trainer')
    parser.add_argument('--model', required=True, choices=['raw_hrnet_w18', 'sota_pointrend', 'sota_segfix', 'sota_bpr', 'sota_masktransfiner'])
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pretrained-w32-file', default=None)
    parser.add_argument('--resnet50-ckpt', default=None)
    parser.add_argument('--bs-1024', type=int, default=4)
    parser.add_argument('--eff-batch', type=int, default=16)
    parser.add_argument('--eval-batch-1024', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1.5e-4)
    parser.add_argument('--min-epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--max-epochs', type=int, default=60)
    parser.add_argument('--clean-min-calib', type=float, default=0.983)
    parser.add_argument('--functional-test', action='store_true')
    args = parser.parse_args()

    pr = Path(args.project_root).resolve()
    for extra in (pr / '纠错/代码/region_guard', pr / '纠错/代码/iterative_correction'):
        if extra.exists() and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    if 'segmentation_models_pytorch' not in sys.modules and importlib.util.find_spec('segmentation_models_pytorch') is None:
        _smp = types.ModuleType('segmentation_models_pytorch')
        _smp.__spec__ = importlib.machinery.ModuleSpec('segmentation_models_pytorch', loader=None)
        sys.modules['segmentation_models_pytorch'] = _smp

    import light_correction.train_lite as train_lite_mod
    from light_correction.train_branches import Phys3DAndTeacherBONAIDataset, _collate_branch
    from light_correction.train_lite import (
        _build_bonai_val_loader,
        configure_runtime,
        materialize_batch,
        prepare_partition,
        write_json,
    )
    train_lite_mod.PROJECT_ROOT = pr

    work_root = configure_runtime(args.work_root)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(20261229)
    np.random.seed(20261229)
    random.seed(20261229)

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

    run_dir = work_root / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_ext_sota_model(
        args.model,
        pretrained_w32_file=args.pretrained_w32_file,
        resnet50_ckpt=args.resnet50_ckpt,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'>>> [{args.run_name}] model={args.model} params={total_params/1e6:.2f}M device={device}', flush=True)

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
    max_ep = 2 if args.functional_test else args.max_epochs
    min_ep = 1 if args.functional_test else args.min_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    est_steps = 2 if args.functional_test else max(1, 2412 // args.eff_batch)

    def lr_lambda(step: int) -> float:
        warm = max(1, est_steps)
        if step < warm:
            return max(0.1, float(step + 1) / float(warm))
        prog = min(1.0, float(step - warm) / float(max(1, 40 * est_steps)))
        return 0.05 + 0.475 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    hist_path = run_dir / 'history.jsonl'
    best_path = run_dir / 'best.pt'
    best_score, best_ep, no_improve = -1.0, 0, 0

    for epoch in range(1, max_ep + 1):
        t0 = time.time()
        sz_1024 = 256 if args.functional_test else 1024
        bonai_ds = Phys3DAndTeacherBONAIDataset(
            cache=args.cache,
            project_root=pr,
            settings={'patch_size': sz_1024, 'train_crops_per_image': 1, 'seed': 20261202, 'validation_seed': 20261202 + 777},
            excluded_groups=excluded_groups,
            phys3d_dir=None,
            teacher_dir=None,
            clean_every=4,
            epoch=epoch - 1,
            functional_test=args.functional_test,
            return_shift_target=False,
        )
        bs = 1 if args.functional_test else args.bs_1024
        bonai_ld = torch.utils.data.DataLoader(
            bonai_ds,
            batch_size=bs,
            shuffle=True,
            num_workers=0 if args.functional_test else 2,
            pin_memory=torch.cuda.is_available(),
            collate_fn=_collate_branch,
            drop_last=False,
        )
        eff_b = 1 if args.functional_test else max(bs, args.eff_batch)
        accum_groups = max(1, int(round(eff_b / bs)))
        n_total = len(bonai_ld)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, nb = 0.0, 0
        micro = 0
        grp_rem = min(accum_groups, n_total)

        for idx, raw_batch in enumerate(bonai_ld, start=1):
            batch = materialize_batch(raw_batch, pin_memory=(device.type == 'cuda'))
            rgb = torch.as_tensor(batch['rgb'], device=device, dtype=torch.float32)
            ini = torch.as_tensor(batch['initial'], device=device, dtype=torch.float32)
            ref = torch.as_tensor(batch['reference'], device=device, dtype=torch.float32)
            val = torch.as_tensor(batch['valid'], device=device, dtype=torch.float32)

            scale = 1.0 / float(max(1, grp_rem))
            with amp_ctx:
                loss = model.compute_loss(rgb, ini, ref, val)
            (loss * scale).backward()
            loss_sum += float(loss.detach().item())
            nb += 1
            micro += 1
            if micro >= grp_rem or idx == n_total:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                micro = 0
                rem = n_total - idx
                grp_rem = min(accum_groups, rem) if rem > 0 else accum_groups

        vm = _stream_eval_prob_rules(model, calib_val_fast, device, {'raw': (0.5, 0.5)})['raw']
        cor_v, cln_v = vm['final_corrupted_macro_iou'], vm['clean_iou']
        score = 0.75 * cor_v + 0.25 * cln_v - (max(0.0, 0.975 - cln_v) * 0.5)
        dt = time.time() - t0
        rec = {
            'epoch': epoch,
            'loss': round(loss_sum / max(1, nb), 5),
            'val1024_cor_iou': round(cor_v, 6),
            'val1024_clean_iou': round(cln_v, 6),
            'score': round(score, 6),
            'seconds': round(dt, 1),
        }
        with hist_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print(
            f'[{args.run_name} ep {epoch}/{max_ep}] loss={rec["loss"]:.4f} '
            f'val1024_cor={cor_v*100:.2f}% clean={cln_v*100:.2f}% score={score:.4f} ({dt:.1f}s)',
            flush=True,
        )
        if score > best_score + 1e-4:
            best_score, best_ep, no_improve = score, epoch, 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'score': score}, best_path)
        else:
            no_improve += 1
            if epoch >= min_ep and no_improve >= args.patience:
                print(f'>>> [{args.run_name}] Early stopped at ep {epoch} (best_ep={best_ep}, score={best_score:.4f})', flush=True)
                break

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=False)['model'], strict=True)

    best_rule, clean_pass = _stream_calibrate_prob_rule(model, calib_1024, device, clean_min=args.clean_min_calib)
    rules = {'direct': (0.5, 0.5), 'calibrated': (best_rule['add_th'], best_rule['erase_th'])}
    calib_res = _stream_eval_prob_rules(model, calib_1024, device, rules, eval_rgb_only=False)
    audit_res = _stream_eval_prob_rules(model, audit_1024, device, rules, eval_rgb_only=True)

    report = {
        'run_name': args.run_name,
        'model': args.model,
        'total_parameters': int(total_params),
        'best_epoch': best_ep,
        'protocol': {
            'train_mode': 'strict_native_bonai_1024_only',
            'eval_mode': 'native_bonai_1024',
            'input_mode': 'mild85 (75.29% BONAI)',
            'min_epochs': min_ep,
            'patience': args.patience,
            'max_epochs': max_ep,
            'clean_min_calib': args.clean_min_calib,
            'zero_distillation': True,
            'zero_teacher': True,
        },
        'clean_threshold_met_on_calib': clean_pass,
        'selected_prob_rule': best_rule,
        'calibrate_1024_mild85_direct': calib_res['direct'],
        'calibrate_1024_mild85_calibrated': calib_res['calibrated'],
        'audit_1024_mild85_direct': audit_res['direct'],
        'audit_1024_mild85_calibrated': audit_res['calibrated'],
    }
    write_json(run_dir / 'final_report.json', report)
    ad, ac = audit_res['direct'], audit_res['calibrated']
    print(
        f'>>> [DONE {args.run_name}] params={total_params/1e6:.2f}M best_ep={best_ep} '
        f'BONAI_dir={ad["final_corrupted_macro_iou"]*100:.2f}%(cln={ad["clean_iou"]*100:.2f}%) '
        f'BONAI_cal={ac["final_corrupted_macro_iou"]*100:.2f}%(cln={ac["clean_iou"]*100:.2f}%) '
        f'rule={best_rule}',
        flush=True,
    )


if __name__ == '__main__':
    main()
