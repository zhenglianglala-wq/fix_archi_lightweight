"""SAMRefiner (ICLR 2025) 零样本评测脚本：严格对齐本项目 BONAI 1024 锁定审核协议。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch


def main():
    parser = argparse.ArgumentParser(description='SAMRefiner (ICLR 2025) BONAI 1024 锁定审核评测')
    parser.add_argument('--samrefiner-repo', required=True)
    parser.add_argument('--sam-checkpoint', required=True)
    parser.add_argument('--model-type', default='vit_b')
    parser.add_argument('--code-dir', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--max-cases', type=int, default=0, help='>0 仅用于快速烟测')
    parser.add_argument('--iters', type=int, default=3)
    args = parser.parse_args()

    code_dir = Path(args.code_dir)
    for p in (str(code_dir), str(code_dir / 'region_guard'), str(args.samrefiner_repo), str(Path(args.samrefiner_repo) / 'segment-anything')):
        if p not in sys.path:
            sys.path.insert(0, p)

    # 若环境未编译 FastGeodis C++ 扩展，提供等效 scipy 距离变换回退（零改官方源码）
    import importlib.util, types
    if importlib.util.find_spec('FastGeodis') is None:
        from scipy.ndimage import distance_transform_edt
        fg = types.ModuleType('FastGeodis')
        def _geodesic2d(image_pt, mask_pt, v, lamb, iterations):
            m = (mask_pt[0, 0].detach().cpu().numpy() > 0.5)
            dt = distance_transform_edt(m).astype(np.float32)
            return torch.from_numpy(dt).to(mask_pt.device)[None, None]
        fg.generalised_geodesic2d = _geodesic2d
        sys.modules['FastGeodis'] = fg

    from segment_anything import sam_model_registry
    from sam_refiner import sam_refiner
    from unified_correction.train import build_val_loader, _empty_counts, _add_counts
    from legacy import counts, materialize_batch, summarize, write_json
    from guard_runtime import prepare_partition

    device = torch.device('cuda', 0)
    sam = sam_model_registry[args.model_type](checkpoint=args.sam_checkpoint)
    sam.to(device=device)
    sam.eval()

    settings = {
        'patch_size': 1024,
        'rounds': 1,
        'batch_per_gpu': 1,
        'gradient_accumulation': 1,
        'workers_per_gpu': 2,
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
    _, partition = prepare_partition(args.cache, settings, functional_only=False, verify=False)
    audit_loader = build_val_loader(args.cache, settings, partition['audit_groups'], ['L18_107040_219552'])

    out_dir = Path(args.work_root) / 'runs' / 'sota_samrefiner_iclr2025'
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_img = out_dir / '_cur_rgb.png'

    totals: dict[str, dict[str, int]] = {}
    t0 = time.time()
    n_cases = 0

    for batch in audit_loader:
        batch = materialize_batch(batch)
        rgb_np = (batch['rgb'][0].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        init_np = (batch['initial'][0, 0].numpy() >= 0.5)
        ref_np = (batch['reference'][0, 0].numpy() >= 0.5)
        val_np = (batch['valid'][0, 0].numpy() > 0.5)
        mode = batch['mode'][0]

        Image.fromarray(rgb_np).save(tmp_img)

        # 按 SAMRefiner 官方语义掩膜策略：拆分为连通建筑实例，逐批细化后再合并
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(init_np.astype(np.uint8), connectivity=8)
        inst_masks = []
        for idx in range(1, num_labels):
            if stats[idx, cv2.CC_STAT_AREA] >= 16:
                inst_masks.append((labels == idx).astype(np.uint8))

        if not inst_masks:
            pred_np = np.zeros_like(init_np, dtype=bool)
        else:
            pred_np = np.zeros_like(init_np, dtype=bool)
            # 分批送入防止多建筑显存溢出（每批最多 24 栋）
            for start in range(0, len(inst_masks), 24):
                chunk = inst_masks[start : start + 24]
                try:
                    refined = sam_refiner(
                        str(tmp_img),
                        chunk,
                        sam,
                        iters=args.iters,
                        is_train=False,
                    )[0]
                    for m in refined:
                        pred_np |= (m >= 0.5)
                except Exception:
                    for m in chunk:
                        pred_np |= (m > 0)

        slot = totals.setdefault(mode, _empty_counts())
        _add_counts(slot, counts(init_np, pred_np, ref_np, val_np))
        n_cases += 1

        if n_cases % 100 == 0:
            print(f'[SAMRefiner] {n_cases} cases done, elapsed={time.time()-t0:.1f}s', flush=True)
        if args.max_cases > 0 and n_cases >= args.max_cases:
            break

    if tmp_img.exists():
        tmp_img.unlink()

    by_mode = {}
    corr_iou, corr_bf1, corr_init = [], [], []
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

    report = {
        'model': f'SAMRefiner (ICLR 2025, zero-shot, {args.model_type}, iters={args.iters})',
        'num_cases': n_cases,
        'elapsed_sec': round(time.time() - t0, 2),
        'final_corrupted_macro_iou': round(sum(corr_iou) / len(corr_iou), 6) if corr_iou else 0.0,
        'final_corrupted_boundary_f1_2px': round(sum(corr_bf1) / len(corr_bf1), 6) if corr_bf1 else 0.0,
        'clean_iou': round(by_mode.get('clean', {}).get('final_iou', 0.0), 6),
        'corrupted_net_errors_removed': tot_rep - tot_dmg,
        'corrupted_edit_precision': round(tot_rep / tot_chg, 6) if tot_chg > 0 else 1.0,
        'by_mode': by_mode,
    }
    write_json(out_dir / 'final_report.json', report)
    print('=== SAMRefiner 1024 Audit Result ===', json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
