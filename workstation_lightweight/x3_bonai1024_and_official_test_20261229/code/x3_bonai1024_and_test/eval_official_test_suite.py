"""Zero-leakage Official BONAI Test (300 images, 1,500 episodes, 1024x1024, verified roof_mask) Evaluator.

Evaluates all paper Backbones, SOTA, Ablations, X1/X3 (3DS & pure BONAI 1024), and Omni M1/M2
under the exact same deterministic native 1024x1024 mild85 protocol (Shift/Partial/Missing/Mixed/Clean),
strictly loading each model's pre-locked trainval-calibrated rule (NEVER recalibrating on official_test).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch


BASE_LW = Path('/home/sxzx409/roof_correction/lightweight')
BONAI_WS_DEFAULT = Path('/home/sxzx409/roof_datasets_20261202/bonai_workspace')
BENCH_ROOT = BASE_LW / 'bench_baselines_sota_3ds_20261209'
BREAKOUT_ROOT = BASE_LW / 'breakout_hrnet_polysdf_20261209'
EARLY_X_ROOT = BASE_LW / 'early_cascade_x_20261214'
OMNI_ROOT = BASE_LW / 'omni_v1v2_bonai1024_20261221'
X3_BONAI_ROOT_DEFAULT = BASE_LW / 'x3_bonai1024_and_official_test_20261229'

VMAMBA_VENDOR = '/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models'
OVERLOCK_VENDOR = '/home/sxzx409/roof_backbone2025_20261202/vendor/OverLoCK'
SEGREFINER_REPO = '/home/sxzx409/roof_sota_bench_20261202/repos/SegRefiner'


def get_model_registry(x3_bonai_root: Path) -> dict[str, dict]:
    return {
        'raw_vmamba_t_3ds': {
            'label': 'Raw VMamba-T + UNet',
            'category': 'Backbone',
            'family': 'bench',
            'bench_type': 'raw_vmamba_t',
            'run_dir': BENCH_ROOT / 'runs/raw_vmamba_t_3ds',
            'eval_bs': 2,
        },
        'raw_overlock_t_3ds': {
            'label': 'Raw OverLoCK-T + UNet',
            'category': 'Backbone',
            'family': 'bench',
            'bench_type': 'raw_overlock_t',
            'run_dir': BENCH_ROOT / 'runs/raw_overlock_t_3ds',
            'eval_bs': 2,
        },
        'raw_hrnet_w18_bonai1024': {
            'label': 'Raw HRNet-W18 + UNet (X3 Backbone)',
            'category': 'Backbone',
            'family': 'ext_sota',
            'ext_type': 'raw_hrnet_w18',
            'run_dir': x3_bonai_root / 'runs/raw_hrnet_w18_bonai1024',
            'eval_bs': 2,
        },
        'sota_segfix_eccv2020_bonai1024': {
            'label': 'SegFix (ECCV 2020)',
            'category': 'SOTA',
            'family': 'ext_sota',
            'ext_type': 'sota_segfix',
            'run_dir': x3_bonai_root / 'runs/sota_segfix_eccv2020_bonai1024',
            'eval_bs': 2,
        },
        'sota_pointrend_cvpr2020_bonai1024': {
            'label': 'PointRend (CVPR 2020)',
            'category': 'SOTA',
            'family': 'ext_sota',
            'ext_type': 'sota_pointrend',
            'run_dir': x3_bonai_root / 'runs/sota_pointrend_cvpr2020_bonai1024',
            'eval_bs': 2,
        },
        'sota_bpr_cvpr2021_bonai1024': {
            'label': 'BPR (CVPR 2021)',
            'category': 'SOTA',
            'family': 'ext_sota',
            'ext_type': 'sota_bpr',
            'run_dir': x3_bonai_root / 'runs/sota_bpr_cvpr2021_bonai1024',
            'eval_bs': 2,
        },
        'sota_masktransfiner_cvpr2022_bonai1024': {
            'label': 'MaskTransfiner (CVPR 2022)',
            'category': 'SOTA',
            'family': 'ext_sota',
            'ext_type': 'sota_masktransfiner',
            'run_dir': x3_bonai_root / 'runs/sota_masktransfiner_cvpr2022_bonai1024',
            'eval_bs': 2,
        },
        'sota_segrefiner_neurips2023_3ds': {
            'label': 'SegRefiner (NeurIPS 2023)',
            'category': 'SOTA',
            'family': 'bench',
            'bench_type': 'sota_segrefiner',
            'run_dir': BENCH_ROOT / 'runs/sota_segrefiner_neurips2023_3ds',
            'eval_bs': 1,
        },
        'sota_crm_cvpr2022_3ds': {
            'label': 'CRM (CVPR 2022)',
            'category': 'SOTA',
            'family': 'bench',
            'bench_type': 'sota_crm',
            'run_dir': BENCH_ROOT / 'runs/sota_crm_cvpr2022_3ds',
            'eval_bs': 4,
        },
        'sota_cascadepsp_cvpr2020_3ds': {
            'label': 'CascadePSP (CVPR 2020)',
            'category': 'SOTA',
            'family': 'bench',
            'bench_type': 'sota_cascadepsp',
            'run_dir': BENCH_ROOT / 'runs/sota_cascadepsp_cvpr2020_3ds',
            'eval_bs': 2,
        },
        'breakout_hrnet_polysdf_3ds': {
            'label': 'HRNet-W18 Blind-RGB (Late Fusion)',
            'category': 'Ablation',
            'family': 'breakout',
            'run_dir': BREAKOUT_ROOT / 'runs/breakout_hrnet_polysdf_3ds',
            'eval_bs': 2,
        },
        'x1_early_cascade_crm_hrnet18': {
            'label': 'X1 (w/o 4D Flow Reg., 3DS)',
            'category': 'Ablation',
            'family': 'early_x',
            'variant': 'x1',
            'run_dir': EARLY_X_ROOT / 'runs/x1_early_cascade_crm_hrnet18',
            'eval_bs': 2,
        },
        'x3_flow_morph_cascade_hrnet18': {
            'label': 'X3 (RegCascadeNet, 3DS)',
            'category': 'Proposed',
            'family': 'early_x',
            'variant': 'x3',
            'run_dir': EARLY_X_ROOT / 'runs/x3_flow_morph_cascade_hrnet18',
            'eval_bs': 2,
        },
        'x3_bonai1024_only': {
            'label': 'X3 (Pure BONAI 1024)',
            'category': 'Proposed',
            'family': 'early_x',
            'variant': 'x3',
            'run_dir': x3_bonai_root / 'runs/x3_bonai1024_only',
            'eval_bs': 2,
        },
        'm1_rigid_sofa_posneg_cascade': {
            'label': 'M1 (Rigid-SOFA Pos/Neg, Pure BONAI 1024)',
            'category': 'NextGen',
            'family': 'omni',
            'variant': 'm1',
            'run_dir': OMNI_ROOT / 'runs/m1_rigid_sofa_posneg_cascade',
            'eval_bs': 2,
        },
        'm2_geco_ode_decoupled_cascade': {
            'label': 'M2 (GeCo-ODE Decoupled, Pure BONAI 1024)',
            'category': 'NextGen',
            'family': 'omni',
            'variant': 'm2',
            'run_dir': OMNI_ROOT / 'runs/m2_geco_ode_decoupled_cascade',
            'eval_bs': 2,
        },
    }


def _bootstrap_imports(bonai_ws: Path) -> None:
    extra_paths = [
        str(bonai_ws / '纠错/代码/region_guard'),
        str(bonai_ws / '纠错/代码/iterative_correction'),
        str(BASE_LW / 'roof_light_iou76_r1r6_c98_20261205/code'),
        str(BASE_LW / 'roof_light_iou76_r1r6_c98_20261205/code/light_correction'),
        str(OMNI_ROOT / 'code'),
        str(OMNI_ROOT / 'code/omni_v1v2'),
        str(OMNI_ROOT / 'code/early_cascade_x'),
        str(OMNI_ROOT / 'code/shared_eval'),
        str(BASE_LW / 'nextgen_chain_v2_20261209/code'),
        str(BASE_LW / 'nextgen_chain_v2_20261209/code/breakout_hrnet_polysdf'),
        str(BENCH_ROOT / 'code'),
        str(X3_BONAI_ROOT_DEFAULT / 'code/bench_ext_sota_20261229'),
        '/home/sxzx409/roof_backbone2025_20261202/code/unified_correction',
        '/home/sxzx409/roof_sota_bench_20261202/code',
        '/home/sxzx409/roof_backbone2025_20261202/pylibs',
    ]
    for p in extra_paths:
        if Path(p).exists() and p not in sys.path:
            sys.path.insert(0, p)

    if 'segmentation_models_pytorch' not in sys.modules and importlib.util.find_spec('segmentation_models_pytorch') is None:
        _smp = types.ModuleType('segmentation_models_pytorch')
        _smp.__spec__ = importlib.machinery.ModuleSpec('segmentation_models_pytorch', loader=None)
        sys.modules['segmentation_models_pytorch'] = _smp


def _build_official_test_loader(test_cache: Path, bonai_ws: Path, batch_size: int, functional_test: bool):
    import light_correction.train_lite as train_lite_mod
    from light_correction.mild_corrupt import DualTierRoofEpisodes
    from light_correction.train_lite import _make_loader, corrupt_severe_fn

    train_lite_mod.PROJECT_ROOT = bonai_ws
    manifest = json.loads((test_cache / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest.get('official_test_used') is True, 'Cache is not an official_test cache!'
    n_imgs = len(manifest['splits']['validation'])
    assert n_imgs == 300, f'Expected 300 official test images, found {n_imgs}'

    settings = {
        'patch_size': 256 if functional_test else 1024,
        'batch_per_gpu': 1 if functional_test else batch_size,
        'workers_per_gpu': 0,
        'precision': 'bfloat16',
        'train_crops_per_image': 1,
        'validation_crops_per_image': 1,
        'seed': 20261202,
        'validation_seed': 20261202 + 777,
    }
    ds = DualTierRoofEpisodes(
        cache=str(test_cache),
        project_root=bonai_ws,
        split='validation',
        settings=settings,
        corrupt_severe_fn=corrupt_severe_fn,
        training=False,
        include_clean=True,
        severity='mild85',
        excluded_groups=[],
        allowed_groups=None,
        return_center_target=False,
    )
    if functional_test:
        ds.indices = ds.indices[:5]
    else:
        assert len(ds) == 1500, f'Expected 1500 official test episodes (300x5), got {len(ds)}'
    return _make_loader(ds, batch_size=settings['batch_per_gpu'], workers=0, shuffle=False)


def _load_state_dict(ckpt_path: Path) -> dict:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        return ckpt['model']
    return ckpt


def _apply_prob_rule(prior: torch.Tensor, prob: torch.Tensor, add_th: float, erase_th: float) -> torch.Tensor:
    is_fg = prior >= 0.5
    pred_add = (~is_fg) & (prob >= add_th)
    pred_keep = is_fg & (prob >= erase_th)
    return (pred_add | pred_keep).float()


@torch.no_grad()
def _eval_bench_streaming(model, loader, device: torch.device, locked_rule: dict) -> tuple[dict, dict]:
    """Streaming bit-exact evaluation for bench Backbones & SOTA (Direct 0.5 + Locked Calibrated Rule + RGB-only)."""
    from light_correction.train_lite import _add_counts, _empty_counts, _summarize_totals, counts

    model.eval()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    add_c = float(locked_rule.get('add_th', 0.5))
    era_c = float(locked_rule.get('erase_th', 0.5))

    tot_dir: dict[str, list[dict[str, int]]] = {}
    tot_cal: dict[str, list[dict[str, int]]] = {}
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
        pred_dir = _apply_prob_rule(ini_cpu, prob, 0.5, 0.5)
        pred_cal = _apply_prob_rule(ini_cpu, prob, add_c, era_c)

        clean_idxs = []
        for i, mode in enumerate(modes):
            ini_np = (ini_cpu[i, 0] >= 0.5).numpy()
            ref_np = (ref[i, 0] >= 0.5).numpy()
            val_np = (val[i, 0] > 0.5).numpy()
            p_d = (pred_dir[i, 0] >= 0.5).numpy()
            p_c = (pred_cal[i, 0] >= 0.5).numpy()

            c_ini = counts(ini_np, ini_np, ref_np, val_np)
            c_d = counts(ini_np, p_d, ref_np, val_np)
            c_c = counts(ini_np, p_c, ref_np, val_np)

            sd = tot_dir.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
            _add_counts(sd[0], c_ini)
            _add_counts(sd[1], c_d)
            _add_counts(sd[2], c_d)

            sc = tot_cal.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
            _add_counts(sc[0], c_ini)
            _add_counts(sc[1], c_c)
            _add_counts(sc[2], c_c)

            if mode == 'clean':
                clean_idxs.append(i)

        if clean_idxs:
            rgb_cl = rgb[clean_idxs]
            zeros = torch.zeros((len(clean_idxs), 1, rgb_cl.shape[-2], rgb_cl.shape[-1]), device=device, dtype=torch.float32)
            with amp:
                p_rgb = model.predict_prob(rgb_cl, zeros).detach().float().cpu()
            for j, i in enumerate(clean_idxs):
                ini_np = (ini_cpu[i, 0] >= 0.5).numpy()
                ref_np = (ref[i, 0] >= 0.5).numpy()
                val_np = (val[i, 0] > 0.5).numpy()
                pr_np = (p_rgb[j, 0] >= 0.5).numpy()
                _add_counts(rgb_totals, counts(ini_np, pr_np, ref_np, val_np))

    return _summarize_totals(tot_dir, rgb_totals), _summarize_totals(tot_cal, rgb_totals)


def evaluate_one(model_key: str, test_cache: Path, bonai_ws: Path, out_dir: Path, x3_bonai_root: Path, functional_test: bool, force: bool) -> None:
    reg = get_model_registry(x3_bonai_root)
    if model_key not in reg:
        raise ValueError(f'Unknown model_key={model_key}. Valid: {list(reg.keys())}')
    spec = reg[model_key]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{model_key}_official_test.json'
    if out_path.exists() and not force and not functional_test:
        print(f'>>> [SKIP {model_key}] already evaluated: {out_path}', flush=True)
        return

    run_dir: Path = spec['run_dir']
    ckpt_path = run_dir / 'best.pt'
    report_path = run_dir / 'final_report.json'
    if not ckpt_path.exists() or not report_path.exists():
        print(f'>>> [MISSING {model_key}] ckpt={ckpt_path.exists()} report={report_path.exists()} ({run_dir})', flush=True)
        return

    _bootstrap_imports(bonai_ws)
    prev_report = json.loads(report_path.read_text(encoding='utf-8'))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()

    family = spec['family']
    if family == 'bench':
        import benchmark_3ds_baselines_sota as bench
        bt = spec['bench_type']
        if bt == 'raw_vmamba_t':
            model = bench.RawBackboneUNetCorrector('vmamba_t', pretrained_file=None, vendor_dir=VMAMBA_VENDOR)
        elif bt == 'raw_overlock_t':
            model = bench.RawBackboneUNetCorrector('overlock_t', pretrained_file=None, vendor_dir=OVERLOCK_VENDOR)
        elif bt == 'sota_crm':
            model = bench.CRMCorrector(fpn_dim=128)
        elif bt == 'sota_cascadepsp':
            model = bench.CascadePSPCorrector(resnet50_ckpt=None)
        elif bt == 'sota_segrefiner':
            model = bench.SegRefiner3DSWrapper(SEGREFINER_REPO, model_channels=96, num_timesteps=6)
        else:
            raise ValueError(bt)
        model.load_state_dict(_load_state_dict(ckpt_path), strict=True)
        model = model.to(device).eval()
        total_params = sum(p.numel() for p in model.parameters())
        locked_rule = prev_report.get('selected_prob_rule', {'add_th': 0.5, 'erase_th': 0.5})
        loader = _build_official_test_loader(test_cache, bonai_ws, spec['eval_bs'], functional_test)
        res_dir, res_cal = _eval_bench_streaming(model, loader, device, locked_rule)
    elif family == 'ext_sota':
        from models_ext_sota import build_ext_sota_model
        model = build_ext_sota_model(spec['ext_type'], pretrained_w32_file=None, resnet50_ckpt=None)
        model.load_state_dict(_load_state_dict(ckpt_path), strict=True)
        model = model.to(device).eval()
        total_params = sum(p.numel() for p in model.parameters())
        locked_rule = prev_report.get('selected_prob_rule', {'add_th': 0.5, 'erase_th': 0.5})
        loader = _build_official_test_loader(test_cache, bonai_ws, spec['eval_bs'], functional_test)
        res_dir, res_cal = _eval_bench_streaming(model, loader, device, locked_rule)
    else:
        from visual_audit_zh import stream_eval_rules
        if family == 'breakout':
            from breakout_hrnet_polysdf.models_breakout import BreakoutHRNetPolySDFNet
            model = BreakoutHRNetPolySDFNet(pretrained_w32_file=None)
        elif family == 'early_x':
            from early_cascade_x.models_x import build_x_model
            model = build_x_model(variant=spec['variant'], pretrained_w32_file=None)
        elif family == 'omni':
            from omni_v1v2.models_omni import build_omni_model
            model = build_omni_model(variant=spec['variant'], pretrained_w32_file=None)
        else:
            raise ValueError(family)
        model.load_state_dict(_load_state_dict(ckpt_path), strict=True)
        model = model.to(device).eval()
        total_params = int(model.count_infer_params()) if hasattr(model, 'count_infer_params') else sum(p.numel() for p in model.parameters())
        locked_rule = prev_report.get('selected_3action_rule', {'add_blank_th': 0.5, 'add_edge_th': 0.5, 'erase_th': 0.5})
        raw_rule = {'add_blank_th': 0.5, 'add_edge_th': 0.5, 'erase_th': 0.5}
        loader = _build_official_test_loader(test_cache, bonai_ws, spec['eval_bs'], functional_test)
        out = stream_eval_rules(model, loader, device, {'direct': (raw_rule, 'working_prior'), 'calibrated': (locked_rule, 'working_prior')})
        res_dir, res_cal = out['direct'], out['calibrated']

    dt = round(time.time() - t0, 1)
    audit_cal_ref = prev_report.get('audit_1024_mild85_calibrated', {})
    payload = {
        'model_key': model_key,
        'label': spec['label'],
        'category': spec['category'],
        'family': family,
        'total_parameters': int(total_params),
        'checkpoint': str(ckpt_path),
        'source_report': str(report_path),
        'locked_trainval_rule': locked_rule,
        'protocol': {
            'dataset': 'BONAI official_test (300 images, 1,500 episodes, 66 tile groups)',
            'resolution': '1024x1024 native',
            'roof_policy': 'verified roof_mask (annotations/roof_coco/bonai_shanghai_xian_test.json)',
            'input_mode': 'mild85',
            'recalibrated_on_test': False,
            'functional_test': bool(functional_test),
        },
        'val_audit_1024_calibrated_ref': {
            'mIoU': audit_cal_ref.get('final_corrupted_macro_iou'),
            'clean_iou': audit_cal_ref.get('clean_iou'),
        },
        'official_test_1024_mild85_direct': res_dir,
        'official_test_1024_mild85_calibrated': res_cal,
        'eval_seconds': dt,
    }
    if not functional_test:
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    bm = res_cal['by_mode']
    print(
        f'>>> [OFFICIAL TEST DONE: {model_key}] params={total_params/1e6:.2f}M '
        f'init={res_cal["initial_corrupted_macro_iou"]*100:.2f}% '
        f'dir={res_dir["final_corrupted_macro_iou"]*100:.2f}%(cln={res_dir["clean_iou"]*100:.2f}%) '
        f'cal={res_cal["final_corrupted_macro_iou"]*100:.2f}%(cln={res_cal["clean_iou"]*100:.2f}%) '
        f'[sh={bm["shift"]["final_iou"]*100:.2f} pa={bm["partial"]["final_iou"]*100:.2f} '
        f'mi={bm["missing"]["final_iou"]*100:.2f} mx={bm["mixed"]["final_iou"]*100:.2f} '
        f'bf1={res_cal["final_corrupted_boundary_f1_2px"]*100:.2f}] ({dt:.1f}s)',
        flush=True,
    )


def summarize_results(out_dir: Path, x3_bonai_root: Path) -> None:
    reg = get_model_registry(x3_bonai_root)
    rows = []
    for k in reg.keys():
        p = out_dir / f'{k}_official_test.json'
        if p.exists():
            rows.append(json.loads(p.read_text(encoding='utf-8')))
    if not rows:
        print('>>> [SUMMARIZE] No official_test result files found yet.', flush=True)
        return

    summary = {
        'dataset': 'BONAI official_test (300 images, 1,500 episodes, native 1024x1024, verified roof_mask, mild85)',
        'recalibrated_on_test': False,
        'models_completed': len(rows),
        'results': rows,
    }
    (out_dir / 'official_test_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    init_iou = rows[0]['official_test_1024_mild85_calibrated']['initial_corrupted_macro_iou'] * 100.0
    lines = [
        '# BONAI Official Test (300 Images / 1,500 Episodes, Native 1024×1024, Verified `roof_mask`) Evaluation Report',
        '',
        f'- **Input (`mild85`) Corrupted Macro IoU**: `{init_iou:.2f}%` (Zero test-set recalibration; every model uses its locked `trainval` calibration rule.)',
        '',
        '| Model | Category | Params (M) | Audit-Val Cal. | **Test Direct (Clean)** | **Test Cal. mIoU** | **Gain (+pp)** | **Test Clean** | Shift | Partial | Missing | Mixed | BF1@2px | Edit Prec. |',
        '| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in rows:
        d = r['official_test_1024_mild85_direct']
        c = r['official_test_1024_mild85_calibrated']
        bm = c['by_mode']
        vref = r.get('val_audit_1024_calibrated_ref', {}).get('mIoU')
        vref_s = f'{vref*100:.2f}%' if isinstance(vref, (int, float)) else '—'
        lines.append(
            f'| {r["label"]} | {r["category"]} | {r["total_parameters"]/1e6:.2f} | {vref_s} | '
            f'{d["final_corrupted_macro_iou"]*100:.2f}% ({d["clean_iou"]*100:.2f}%) | '
            f'**{c["final_corrupted_macro_iou"]*100:.2f}%** | +{c["corrupted_gain_pp"]:.2f} | '
            f'{c["clean_iou"]*100:.2f}% | {bm["shift"]["final_iou"]*100:.2f}% | '
            f'{bm["partial"]["final_iou"]*100:.2f}% | {bm["missing"]["final_iou"]*100:.2f}% | '
            f'{bm["mixed"]["final_iou"]*100:.2f}% | {c["final_corrupted_boundary_f1_2px"]*100:.2f}% | '
            f'{c["corrupted_edit_precision"]*100:.2f}% |'
        )
    md_path = out_dir / 'OFFICIAL_TEST_REPORT.md'
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'>>> [SUMMARIZE OK] Wrote {md_path} ({len(rows)} models)', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Official BONAI Test Suite Evaluator (300 images, roof_mask)')
    parser.add_argument('--model-key', default=None)
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--test-cache', default=str(BONAI_WS_DEFAULT / 'prepared/official_test_v1'))
    parser.add_argument('--bonai-ws', default=str(BONAI_WS_DEFAULT))
    parser.add_argument('--out-dir', default=str(X3_BONAI_ROOT_DEFAULT / 'official_test_results'))
    parser.add_argument('--x3-bonai-root', default=str(X3_BONAI_ROOT_DEFAULT))
    parser.add_argument('--functional-test', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    x3_root = Path(args.x3_bonai_root)
    if args.model_key:
        evaluate_one(args.model_key, Path(args.test_cache), Path(args.bonai_ws), out_dir, x3_root, args.functional_test, args.force)
    if args.summarize:
        summarize_results(out_dir, x3_root)


if __name__ == '__main__':
    main()
