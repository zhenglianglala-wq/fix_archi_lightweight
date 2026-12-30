"""Downstream Roof Segmentation Utility Experiment (Zero-Leakage 3-Way Geographically Disjoint Split).

Proves the real end-to-end value of roof annotation correction for downstream RGB segmentation:
- Corrector training split: BONAI development_train (2,412 imgs, 201 tile groups) — untouched here.
- Downstream seg train/val split: BONAI development_val (576 imgs, 48 tile groups, excluding stadium
  L18_107040_219552) — 100% geographically UNSEEN by every corrector! Split cleanly by tile group into
  480 seg-train (40 groups) + 96 seg-val (8 groups).
- Downstream blind test split: BONAI official_test (300 imgs, 66 tile groups, verified roof_mask) —
  100% unseen by both correctors and downstream segmentation models!

Supports BOTH Experiment A & Experiment B:
- Exp A (~75% Noisy Labels -> Cleaned -> Seg Retrain):
    A1_noisy_75, A2_cascadepsp_cleaned, A3_x3_cleaned, A4_best_omni_cleaned, A5_orig_100_oracle
- Exp B (100% Original BONAI Labels -> Refined by Ours -> Seg Retrain + Top-16 Visual Diff Audit):
    B1_orig_refined_x3, B2_orig_refined_omni

Neutral downstream segmenter: Standard ImageNet-pretrained ResNet-50 + 4-level FPN (pure 3ch RGB -> roof mask,
native 1024x1024, zero prior mask at inference, architecturally disjoint from HRNet-W18 correctors).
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
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models


BASE_LW = Path('/home/sxzx409/roof_correction/lightweight')
BONAI_WS_DEFAULT = Path('/home/sxzx409/roof_datasets_20261202/bonai_workspace')
BENCH_ROOT = BASE_LW / 'bench_baselines_sota_3ds_20261209'
EARLY_X_ROOT = BASE_LW / 'early_cascade_x_20261214'
OMNI_ROOT = BASE_LW / 'omni_v1v2_bonai1024_20261221'
X3_BONAI_ROOT = BASE_LW / 'x3_bonai1024_and_official_test_20261229'
RESNET50_CKPT_DEFAULT = '/home/sxzx409/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth'
EXCLUDED_GROUPS = {'L18_107040_219552'}
MODES = ('shift', 'partial', 'missing', 'mixed')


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
        str(BENCH_ROOT / 'code'),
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


# =============================================================================
# 1. Neutral Downstream RGB Roof Segmentation Network (ResNet-50 + FPN, native 1024)
# =============================================================================


class ResNet50FPNSeg(nn.Module):
    """Standard neutral ResNet-50 + FPN binary roof segmenter (pure 3ch RGB -> 1ch roof logits)."""

    def __init__(self, resnet50_ckpt: str | None = None, fpn_dim: int = 128):
        super().__init__()
        backbone = tv_models.resnet50(weights=None)
        if resnet50_ckpt and Path(resnet50_ckpt).exists():
            sd = torch.load(resnet50_ckpt, map_location='cpu', weights_only=False)
            backbone.load_state_dict(sd, strict=False)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  # s4, 256
        self.layer2 = backbone.layer2  # s8, 512
        self.layer3 = backbone.layer3  # s16, 1024
        self.layer4 = backbone.layer4  # s32, 2048

        self.lat4 = nn.Conv2d(2048, fpn_dim, 1)
        self.lat3 = nn.Conv2d(1024, fpn_dim, 1)
        self.lat2 = nn.Conv2d(512, fpn_dim, 1)
        self.lat1 = nn.Conv2d(256, fpn_dim, 1)

        def _smooth(c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, bias=False),
                nn.GroupNorm(16, c),
                nn.ReLU(inplace=True),
            )

        self.s4 = _smooth(fpn_dim)
        self.s3 = _smooth(fpn_dim)
        self.s2 = _smooth(fpn_dim)
        self.s1 = _smooth(fpn_dim)

        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * 4, fpn_dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, fpn_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1, bias=False),
            nn.GroupNorm(8, fpn_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_dim // 2, 1, 1),
        )
        self.register_buffer('img_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('img_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        h, w = rgb.shape[-2:]
        x = (rgb - self.img_mean) / self.img_std
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode='bilinear', align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode='bilinear', align_corners=False)

        t = p1.shape[-2:]
        f1 = self.s1(p1)
        f2 = F.interpolate(self.s2(p2), size=t, mode='bilinear', align_corners=False)
        f3 = F.interpolate(self.s3(p3), size=t, mode='bilinear', align_corners=False)
        f4 = F.interpolate(self.s4(p4), size=t, mode='bilinear', align_corners=False)
        logits_s4 = self.fuse(torch.cat([f1, f2, f3, f4], dim=1))
        return F.interpolate(logits_s4, size=(h, w), mode='bilinear', align_corners=False)


# =============================================================================
# 2. Label Generation & Corrector Cleaning (Zero-Leakage Unseen 576-Image Pool)
# =============================================================================


def _get_unseen_pool_split(trainval_cache: Path) -> tuple[list[dict], list[dict]]:
    """Deterministic 480 seg-train (40 groups) + 96 seg-val (8 groups) from unseen development_val (576 imgs)."""
    manifest = json.loads((trainval_cache / 'manifest.json').read_text(encoding='utf-8'))
    val_recs = [r for r in manifest['splits']['validation'] if r['group'] not in EXCLUDED_GROUPS]
    val_recs.sort(key=lambda r: r['image'])
    groups = sorted({r['group'] for r in val_recs})
    rng = random.Random(20261229)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    n_val_g = max(1, int(round(len(shuffled) / 6.0)))  # 8 of 48 groups (~96 imgs)
    val_group_set = set(shuffled[:n_val_g])
    seg_train = [r for r in val_recs if r['group'] not in val_group_set]
    seg_val = [r for r in val_recs if r['group'] in val_group_set]
    return seg_train, seg_val


def _compute_binary_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    from scipy.ndimage import binary_dilation, binary_erosion

    v = valid.astype(bool)
    p = pred.astype(bool) & v
    g = gt.astype(bool) & v
    tp = int((p & g).sum())
    fp = int((p & (~g)).sum())
    fn = int(((~p) & g).sum())

    # 2px boundary F1
    st3 = np.ones((3, 3), dtype=bool)
    st5 = np.ones((5, 5), dtype=bool)
    pb = p ^ binary_erosion(p, structure=st3, border_value=0)
    gb = g ^ binary_erosion(g, structure=st3, border_value=0)
    pb_dil = binary_dilation(pb, structure=st5)
    gb_dil = binary_dilation(gb, structure=st5)
    b_tp_p = int((pb & gb_dil).sum())
    b_tp_g = int((gb & pb_dil).sum())
    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'b_tp_p': b_tp_p,
        'b_pred': int(pb.sum()),
        'b_tp_g': b_tp_g,
        'b_gt': int(gb.sum()),
    }


def _summarize_binary_metrics(acc: dict[str, int]) -> dict[str, float]:
    tp, fp, fn = acc['tp'], acc['fp'], acc['fn']
    iou = tp / max(1, tp + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * tp / max(1, 2 * tp + fp + fn)
    bp = acc['b_tp_p'] / max(1, acc['b_pred'])
    br = acc['b_tp_g'] / max(1, acc['b_gt'])
    bf1 = 2.0 * bp * br / max(1e-8, bp + br) if (bp + br) > 0 else 0.0
    return {
        'iou': round(iou, 6),
        'f1': round(f1, 6),
        'precision': round(prec, 6),
        'recall': round(rec, 6),
        'bf1_2px': round(bf1, 6),
    }


def _pick_best_omni_spec() -> tuple[str, Path, str]:
    """Pick best available Omni model (m1 vs m2) strictly by trainval audit_1024 mIoU (zero test leakage)."""
    best_score = -1.0
    best = None
    for variant, run_name in (
        ('m1', 'm1_rigid_sofa_posneg_cascade'),
        ('m2', 'm2_geco_ode_decoupled_cascade'),
    ):
        rdir = OMNI_ROOT / 'runs' / run_name
        rp = rdir / 'final_report.json'
        ck = rdir / 'best.pt'
        if rp.exists() and ck.exists():
            d = json.loads(rp.read_text(encoding='utf-8'))
            sc = float(d.get('audit_1024_mild85_calibrated', {}).get('final_corrupted_macro_iou', -1.0))
            if sc > best_score:
                best_score = sc
                best = (variant, rdir, run_name)
    if best is None:
        raise FileNotFoundError('Neither M1 nor M2 completed with best.pt + final_report.json yet.')
    return best


def _load_corrector(corrector_key: str, device: torch.device):
    """Load corrector model + locked trainval calibration rule (zero test leakage)."""
    if corrector_key == 'cascadepsp':
        import benchmark_3ds_baselines_sota as bench
        rdir = BENCH_ROOT / 'runs/sota_cascadepsp_cvpr2020_3ds'
        model = bench.CascadePSPCorrector(resnet50_ckpt=None)
        ck = torch.load(rdir / 'best.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'] if 'model' in ck else ck, strict=True)
        rep = json.loads((rdir / 'final_report.json').read_text(encoding='utf-8'))
        rule = rep.get('selected_prob_rule', {'add_th': 0.5, 'erase_th': 0.5})
        return model.to(device).eval(), 'bench', rule, 'sota_cascadepsp_cvpr2020_3ds'

    if corrector_key == 'x3':
        from early_cascade_x.models_x import build_x_model
        # Prefer newly trained pure BONAI 1024 X3 if available, else 3DS X3
        cand = X3_BONAI_ROOT / 'runs/x3_bonai1024_only'
        if not (cand / 'best.pt').exists() or not (cand / 'final_report.json').exists():
            cand = EARLY_X_ROOT / 'runs/x3_flow_morph_cascade_hrnet18'
        model = build_x_model(variant='x3', pretrained_w32_file=None)
        ck = torch.load(cand / 'best.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'] if 'model' in ck else ck, strict=True)
        rep = json.loads((cand / 'final_report.json').read_text(encoding='utf-8'))
        rule = rep.get('selected_3action_rule', {'add_blank_th': 0.5, 'add_edge_th': 0.5, 'erase_th': 0.5})
        return model.to(device).eval(), 'stream', rule, cand.name

    if corrector_key == 'best_omni':
        from omni_v1v2.models_omni import build_omni_model
        variant, rdir, rname = _pick_best_omni_spec()
        model = build_omni_model(variant=variant, pretrained_w32_file=None)
        ck = torch.load(rdir / 'best.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'] if 'model' in ck else ck, strict=True)
        rep = json.loads((rdir / 'final_report.json').read_text(encoding='utf-8'))
        rule = rep.get('selected_3action_rule', {'add_blank_th': 0.5, 'add_edge_th': 0.5, 'erase_th': 0.5})
        return model.to(device).eval(), 'stream', rule, rname

    raise ValueError(f'Unknown corrector_key={corrector_key}')


@torch.no_grad()
def _correct_mask_single(model, family: str, rule: dict, rgb_np: np.ndarray, prior_np: np.ndarray, device: torch.device) -> np.ndarray:
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    rgb_t = torch.from_numpy(rgb_np.transpose(2, 0, 1).copy()).float().div_(255.0).unsqueeze(0).to(device)
    pri_t = torch.from_numpy(prior_np.astype(np.float32).copy()).unsqueeze(0).unsqueeze(0).to(device)
    if family == 'bench':
        with amp:
            prob = model.predict_prob(rgb_t, pri_t).float()
        add_th = float(rule.get('add_th', 0.5))
        era_th = float(rule.get('erase_th', 0.5))
        is_fg = pri_t >= 0.5
        out = ((~is_fg) & (prob >= add_th)) | (is_fg & (prob >= era_th))
        return out[0, 0].cpu().numpy().astype(np.uint8)
    else:
        from visual_audit_zh import apply_3action_rule_tensor
        with amp:
            pred_t = model.predict_prob(rgb_t, pri_t)
        if len(pred_t) >= 4:
            _, p_fin, _, w_pri = pred_t[:4]
        else:
            _, p_fin, _ = pred_t[:3]
            w_pri = pri_t
        out = apply_3action_rule_tensor(
            w_pri.float(),
            p_fin.float(),
            float(rule.get('add_blank_th', 0.5)),
            float(rule.get('add_edge_th', 0.5)),
            float(rule.get('erase_th', 0.5)),
        )
        return (out[0, 0] >= 0.5).cpu().numpy().astype(np.uint8)


def _export_expb_visual_diff(diff_records: list[dict], out_png: Path, out_json: Path, bonai_ws: Path, top_k: int = 16) -> None:
    """Export Top-16 most-modified original BONAI images for human visual inspection of real GT errors fixed."""
    ranked = sorted(diff_records, key=lambda r: r['changed_px'], reverse=True)[:top_k]
    out_json.write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding='utf-8')
    if not ranked:
        return
    tile = 320
    header = 28
    cols = 4  # RGB | Orig | Refined | Diff (Green=Added, Red=Removed)
    rows = len(ranked)
    canvas = Image.new('RGB', (cols * tile, rows * (tile + header)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    for r_idx, rec in enumerate(ranked):
        y0 = r_idx * (tile + header)
        with Image.open(bonai_ws / 'datasets/BONAI' / rec['image']) as im:
            rgb = np.asarray(im.convert('RGB'))
        orig = np.load(rec['orig_mask_path'])['mask'].astype(bool)
        refd = np.load(rec['refined_mask_path'])['mask'].astype(bool)

        def _overlay(base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
            out = base.astype(np.float32).copy()
            c = np.array(color, dtype=np.float32)
            out[mask] = out[mask] * 0.55 + c * 0.45
            return out.clip(0, 255).astype(np.uint8)

        p_orig = _overlay(rgb, orig, (40, 160, 255))
        p_refd = _overlay(rgb, refd, (40, 220, 120))
        diff_im = rgb.astype(np.float32).copy()
        added = refd & (~orig)
        removed = orig & (~refd)
        same = refd & orig
        diff_im[same] = diff_im[same] * 0.75 + np.array([180, 180, 180]) * 0.25
        diff_im[added] = diff_im[added] * 0.25 + np.array([0, 255, 60]) * 0.75
        diff_im[removed] = diff_im[removed] * 0.25 + np.array([255, 40, 40]) * 0.75
        p_diff = diff_im.clip(0, 255).astype(np.uint8)

        title = (
            f"#{r_idx+1} {Path(rec['image']).stem} | "
            f"+{rec['added_px']}px(Green) -{rec['removed_px']}px(Red) | "
            f"IoU(Orig,Refined)={rec['agreement_iou']*100:.2f}%"
        )
        draw.text((8, y0 + 6), title, fill=(240, 240, 240))
        for c_idx, arr in enumerate((rgb, p_orig, p_refd, p_diff)):
            im_small = Image.fromarray(arr).resize((tile, tile), Image.BILINEAR)
            canvas.paste(im_small, (c_idx * tile, y0 + header))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f'>>> [EXP-B VISUAL] Saved Top-{len(ranked)} orig-vs-refined inspection grid: {out_png}', flush=True)


def prepare_arm_labels(
    arm_name: str,
    base_source: str,
    corrector_key: str | None,
    trainval_cache: Path,
    bonai_ws: Path,
    labels_root: Path,
    device: torch.device,
    functional_test: bool,
) -> dict:
    """Create or reuse cached binary roof masks for a downstream arm, logging exact label quality vs Orig GT."""
    arm_dir = labels_root / arm_name
    meta_path = arm_dir / 'label_quality.json'
    if meta_path.exists() and not functional_test:
        print(f'>>> [LABELS CACHE HIT] {arm_name}: {meta_path}', flush=True)
        return json.loads(meta_path.read_text(encoding='utf-8'))

    from light_correction.mild_corrupt import corrupt_mild_85

    arm_dir.mkdir(parents=True, exist_ok=True)
    seg_train, seg_val = _get_unseen_pool_split(trainval_cache)
    all_recs = [('train', r) for r in seg_train] + [('val', r) for r in seg_val]
    if functional_test:
        all_recs = [('train', r) for r in seg_train[:4]] + [('val', r) for r in seg_val[:2]]

    model, family, rule, resolved_name = (None, '', {}, 'none')
    if corrector_key is not None:
        model, family, rule, resolved_name = _load_corrector(corrector_key, device)

    acc = {k: 0 for k in ('tp', 'fp', 'fn', 'b_tp_p', 'b_pred', 'b_tp_g', 'b_gt')}
    orig_dir = labels_root / 'A5_orig_100_oracle'
    diff_records = []
    t0 = time.time()

    for idx, (split_tag, rec) in enumerate(all_recs):
        with np.load(trainval_cache / rec['cache_file']) as arrs:
            instances = arrs['instances']
            valid = arrs['valid'].astype(bool)
        orig_mask = (instances > 0).astype(np.uint8)
        if functional_test:
            instances = instances[:256, :256]
            valid = valid[:256, :256]
            orig_mask = orig_mask[:256, :256]

        if base_source == 'orig_100':
            prior = orig_mask.copy()
        elif base_source == 'noisy_75':
            mode = MODES[idx % len(MODES)]
            rng = np.random.default_rng(20261229 + idx * 1009)
            prior_f, _ = corrupt_mild_85(instances, valid, rng, mode)
            prior = (prior_f >= 0.5).astype(np.uint8)
        else:
            raise ValueError(base_source)

        if model is not None:
            with Image.open(bonai_ws / 'datasets/BONAI' / rec['image']) as im:
                rgb_np = np.asarray(im.convert('RGB'))
            if functional_test:
                rgb_np = rgb_np[:256, :256]
            final_mask = _correct_mask_single(model, family, rule, rgb_np, prior, device)
        else:
            final_mask = prior

        m = _compute_binary_metrics(final_mask, orig_mask, valid)
        for k, v in m.items():
            acc[k] += v

        stem = Path(rec['image']).stem
        mask_path = arm_dir / f'{stem}.npz'
        np.savez_compressed(mask_path, mask=final_mask.astype(np.uint8), valid=valid.astype(np.uint8))

        if base_source == 'orig_100' and model is not None and not functional_test:
            om = orig_mask.astype(bool) & valid
            fm = final_mask.astype(bool) & valid
            added = int((fm & (~om)).sum())
            removed = int((om & (~fm)).sum())
            inter = int((fm & om).sum())
            union = int((fm | om).sum())
            orig_ref_p = orig_dir / f'{stem}.npz'
            if orig_ref_p.exists():
                diff_records.append({
                    'image': rec['image'],
                    'orig_mask_path': str(orig_ref_p),
                    'refined_mask_path': str(mask_path),
                    'added_px': added,
                    'removed_px': removed,
                    'changed_px': added + removed,
                    'agreement_iou': round(inter / max(1, union), 6),
                })

    if model is not None:
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    stats = _summarize_binary_metrics(acc)
    meta = {
        'arm_name': arm_name,
        'base_source': base_source,
        'corrector_key': corrector_key,
        'resolved_corrector': resolved_name,
        'locked_rule': rule,
        'n_images': len(all_recs),
        'label_quality_vs_orig_gt': stats,
        'prep_seconds': round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(
        f'>>> [LABELS READY] {arm_name} ({resolved_name}) n={len(all_recs)} '
        f'label_IoU_vs_orig={stats["iou"]*100:.2f}% BF1={stats["bf1_2px"]*100:.2f}% ({meta["prep_seconds"]}s)',
        flush=True,
    )
    if diff_records:
        _export_expb_visual_diff(
            diff_records,
            arm_dir / f'{arm_name}_orig_vs_refined_top16.png',
            arm_dir / f'{arm_name}_orig_vs_refined_top16.json',
            bonai_ws,
            top_k=16,
        )
    return meta


# =============================================================================
# 3. Pure RGB Roof Segmentation Dataset, Training & Official Test Evaluation
# =============================================================================


class RGBRoofSegDataset(Dataset):
    def __init__(self, records: list[dict], mask_dir: Path | None, bonai_ws: Path, cache_dir: Path | None, training: bool, functional_test: bool):
        self.records = records
        self.mask_dir = mask_dir
        self.bonai_ws = bonai_ws
        self.cache_dir = cache_dir
        self.training = training
        self.functional_test = functional_test

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        with Image.open(self.bonai_ws / 'datasets/BONAI' / rec['image']) as im:
            rgb = np.asarray(im.convert('RGB'))
        if self.mask_dir is not None:
            stem = Path(rec['image']).stem
            with np.load(self.mask_dir / f'{stem}.npz') as arr:
                mask = arr['mask'].astype(np.float32)
                valid = arr['valid'].astype(np.float32)
        else:
            assert self.cache_dir is not None
            with np.load(self.cache_dir / rec['cache_file']) as arr:
                mask = (arr['instances'] > 0).astype(np.float32)
                valid = arr['valid'].astype(np.float32)
        if self.functional_test:
            rgb = rgb[:256, :256]
            mask = mask[:256, :256]
            valid = valid[:256, :256]

        rgb_t = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255.0)
        mask_t = torch.from_numpy(mask.copy()).unsqueeze(0)
        val_t = torch.from_numpy(valid.copy()).unsqueeze(0)
        return {'rgb': rgb_t, 'mask': mask_t, 'valid': val_t}


def _seg_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    m = (valid > 0.5).float()
    t = target.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), t, reduction='none')
    loss_bce = (bce * m).sum() / m.sum().clamp_min(1.0)
    p = torch.sigmoid(logits.float()) * m
    tm = t * m
    inter = (p * tm).sum(dim=(1, 2, 3))
    denom = (p + tm).sum(dim=(1, 2, 3))
    loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    # Mild Sobel gradient loss for crisp roof edges
    dy_p, dy_t = p[:, :, 1:, :] - p[:, :, :-1, :], tm[:, :, 1:, :] - tm[:, :, :-1, :]
    dx_p, dx_t = p[:, :, :, 1:] - p[:, :, :, :-1], tm[:, :, :, 1:] - tm[:, :, :, :-1]
    vy, vx = m[:, :, 1:, :], m[:, :, :, 1:]
    loss_g = 0.5 * (
        ((dy_p - dy_t).abs() * vy).sum() / vy.sum().clamp_min(1.0)
        + ((dx_p - dx_t).abs() * vx).sum() / vx.sum().clamp_min(1.0)
    )
    return loss_bce + loss_dice + 0.5 * loss_g


@torch.no_grad()
def _eval_seg_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    acc = {k: 0 for k in ('tp', 'fp', 'fn', 'b_tp_p', 'b_pred', 'b_tp_g', 'b_gt')}
    for batch in loader:
        rgb = batch['rgb'].to(device, non_blocking=True)
        mask = batch['mask'].numpy()
        val = batch['valid'].numpy()
        with amp:
            prob = torch.sigmoid(model(rgb).float()).cpu().numpy()
        for i in range(prob.shape[0]):
            m = _compute_binary_metrics(prob[i, 0] >= 0.5, mask[i, 0] >= 0.5, val[i, 0] > 0.5)
            for k, v in m.items():
                acc[k] += v
    return _summarize_binary_metrics(acc)


def run_arm(
    arm_name: str,
    base_source: str,
    corrector_key: str | None,
    work_root: Path,
    bonai_ws: Path,
    resnet50_ckpt: str,
    bs: int,
    eff_batch: int,
    lr: float,
    min_epochs: int,
    patience: int,
    max_epochs: int,
    functional_test: bool,
) -> None:
    run_dir = work_root / 'runs' / arm_name
    rep_path = run_dir / 'final_report.json'
    if rep_path.exists() and not functional_test:
        print(f'>>> [SKIP ARM {arm_name}] final_report.json already exists', flush=True)
        return

    _bootstrap_imports(bonai_ws)
    trainval_cache = bonai_ws / 'prepared/native_full_v1'
    test_cache = bonai_ws / 'prepared/official_test_v1'
    labels_root = work_root / 'labels'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Step 1: Prepare (or load cached) arm masks on the 576 unseen development_val images
    label_meta = prepare_arm_labels(
        arm_name, base_source, corrector_key, trainval_cache, bonai_ws, labels_root, device, functional_test
    )

    # Step 2: Deterministic seed & neutral ResNet-50 FPN segmenter (100% identical across all arms!)
    torch.manual_seed(20261229)
    np.random.seed(20261229)
    random.seed(20261229)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20261229)

    seg_train_recs, seg_val_recs = _get_unseen_pool_split(trainval_cache)
    test_manifest = json.loads((test_cache / 'manifest.json').read_text(encoding='utf-8'))
    test_recs = sorted(test_manifest['splits']['validation'], key=lambda r: r['image'])
    if functional_test:
        seg_train_recs = seg_train_recs[:4]
        seg_val_recs = seg_val_recs[:2]
        test_recs = test_recs[:2]

    arm_mask_dir = labels_root / arm_name
    train_ds = RGBRoofSegDataset(seg_train_recs, arm_mask_dir, bonai_ws, None, training=True, functional_test=functional_test)
    val_ds = RGBRoofSegDataset(seg_val_recs, arm_mask_dir, bonai_ws, None, training=False, functional_test=functional_test)
    val_clean_ds = RGBRoofSegDataset(seg_val_recs, None, bonai_ws, trainval_cache, training=False, functional_test=functional_test)
    test_ds = RGBRoofSegDataset(test_recs, None, bonai_ws, test_cache, training=False, functional_test=functional_test)

    actual_bs = 1 if functional_test else bs
    train_ld = DataLoader(train_ds, batch_size=actual_bs, shuffle=True, num_workers=0 if functional_test else 2, pin_memory=torch.cuda.is_available())
    val_ld = DataLoader(val_ds, batch_size=1 if functional_test else 4, shuffle=False, num_workers=0)
    val_clean_ld = DataLoader(val_clean_ds, batch_size=1 if functional_test else 4, shuffle=False, num_workers=0)
    test_ld = DataLoader(test_ds, batch_size=1 if functional_test else 4, shuffle=False, num_workers=0)

    run_dir.mkdir(parents=True, exist_ok=True)
    model = ResNet50FPNSeg(resnet50_ckpt=resnet50_ckpt, fpn_dim=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'>>> [SEG START {arm_name}] ResNet50-FPN params={n_params/1e6:.2f}M train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}', flush=True)

    max_ep = 2 if functional_test else max_epochs
    min_ep = 1 if functional_test else min_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    accum = max(1, int(round((1 if functional_test else eff_batch) / actual_bs)))
    steps_per_ep = max(1, math.ceil(len(train_ld) / accum))

    def lr_lambda(step: int) -> float:
        warm = max(1, steps_per_ep)
        if step < warm:
            return max(0.1, float(step + 1) / float(warm))
        prog = min(1.0, float(step - warm) / float(max(1, max_ep * steps_per_ep - warm)))
        return 0.05 + 0.475 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()

    best_val_iou, best_ep, no_imp = -1.0, 0, 0
    best_path = run_dir / 'best.pt'
    hist_path = run_dir / 'history.jsonl'

    for ep in range(1, max_ep + 1):
        t0 = time.time()
        aug_rng = random.Random(20261229 + ep * 997)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, nb = 0.0, 0
        micro, grp_rem = 0, min(accum, len(train_ld))

        for idx, batch in enumerate(train_ld, start=1):
            rgb = batch['rgb'].to(device, non_blocking=True)
            msk = batch['mask'].to(device, non_blocking=True)
            val = batch['valid'].to(device, non_blocking=True)

            # D4 rotation + flip + mild photometric jitter (identical across all arms)
            k = aug_rng.randint(0, 3)
            if k:
                rgb = torch.rot90(rgb, k, dims=(-2, -1))
                msk = torch.rot90(msk, k, dims=(-2, -1))
                val = torch.rot90(val, k, dims=(-2, -1))
            if aug_rng.random() < 0.5:
                rgb = torch.flip(rgb, dims=(-1,))
                msk = torch.flip(msk, dims=(-1,))
                val = torch.flip(val, dims=(-1,))
            if aug_rng.random() < 0.7:
                gain = torch.empty((rgb.shape[0], 1, 1, 1), device=device).uniform_(0.88, 1.12)
                bias = torch.empty((rgb.shape[0], 1, 1, 1), device=device).uniform_(-0.05, 0.05)
                rgb = (rgb * gain + bias).clamp(0.0, 1.0)

            scale = 1.0 / float(max(1, grp_rem))
            with amp_ctx:
                logits = model(rgb)
            loss = _seg_loss(logits, msk, val)
            (loss * scale).backward()
            loss_sum += float(loss.detach().item())
            nb += 1
            micro += 1
            if micro >= grp_rem or idx == len(train_ld):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                micro = 0
                rem = len(train_ld) - idx
                grp_rem = min(accum, rem) if rem > 0 else accum

        # Early stopping strictly on the arm's own val labels (zero clean-oracle leakage!)
        val_m = _eval_seg_loader(model, val_ld, device)
        dt = time.time() - t0
        rec = {'epoch': ep, 'loss': round(loss_sum / max(1, nb), 5), 'arm_val_iou': val_m['iou'], 'seconds': round(dt, 1)}
        with hist_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print(f'[{arm_name} ep {ep}/{max_ep}] loss={rec["loss"]:.4f} arm_val_iou={val_m["iou"]*100:.2f}% ({dt:.1f}s)', flush=True)
        if val_m['iou'] > best_val_iou + 1e-4:
            best_val_iou, best_ep, no_imp = val_m['iou'], ep, 0
            torch.save({'model': model.state_dict(), 'epoch': ep, 'arm_val_iou': best_val_iou}, best_path)
        else:
            no_imp += 1
            if ep >= min_ep and no_imp >= patience:
                print(f'>>> [{arm_name}] Early stopped at ep {ep} (best_ep={best_ep}, arm_val_iou={best_val_iou*100:.2f}%)', flush=True)
                break

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=False)['model'], strict=True)

    clean_val_metrics = _eval_seg_loader(model, val_clean_ld, device)
    official_test_metrics = _eval_seg_loader(model, test_ld, device)
    report = {
        'arm_name': arm_name,
        'segmenter': 'ResNet50-FPN (pure RGB, native 1024x1024, zero prior)',
        'segmenter_params': int(n_params),
        'label_meta': label_meta,
        'best_epoch': best_ep,
        'best_arm_val_iou': best_val_iou,
        'seg_val_clean_96': clean_val_metrics,
        'official_test_300': official_test_metrics,
        'protocol': {
            'split_policy': '3-way geographically disjoint (201 corrector-train / 48 unseen seg-train+val / 66 official_test)',
            'early_stopping_on_own_arm_labels': True,
            'native_resolution': '1024x1024',
            'functional_test': bool(functional_test),
        },
    }
    if not functional_test:
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(
        f'>>> [SEG DONE {arm_name}] label_IoU={label_meta["label_quality_vs_orig_gt"]["iou"]*100:.2f}% '
        f'-> official_test_300: IoU={official_test_metrics["iou"]*100:.2f}% '
        f'F1={official_test_metrics["f1"]*100:.2f}% BF1@2px={official_test_metrics["bf1_2px"]*100:.2f}%',
        flush=True,
    )


def summarize(work_root: Path) -> None:
    order = [
        'A1_noisy_75',
        'A2_cascadepsp_cleaned',
        'A3_x3_cleaned',
        'A4_best_omni_cleaned',
        'A5_orig_100_oracle',
        'B1_orig_refined_x3',
        'B2_orig_refined_omni',
    ]
    rows = []
    for name in order:
        p = work_root / 'runs' / name / 'final_report.json'
        if p.exists():
            rows.append(json.loads(p.read_text(encoding='utf-8')))
    if not rows:
        print('>>> [SUMMARIZE] No downstream segmentation reports found yet.', flush=True)
        return

    (work_root / 'downstream_seg_summary.json').write_text(
        json.dumps({'arms_completed': len(rows), 'results': rows}, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    noisy_iou = next((r['official_test_300']['iou'] for r in rows if r['arm_name'] == 'A1_noisy_75'), None)
    oracle_iou = next((r['official_test_300']['iou'] for r in rows if r['arm_name'] == 'A5_orig_100_oracle'), None)

    lines = [
        '# Downstream RGB Roof Segmentation Utility Report (BONAI Native 1024×1024, Zero-Leakage 3-Way Split)',
        '',
        '- **Protocol**: Correctors trained on 201 tiles (`development_train`, 2,412 imgs) → Downstream ResNet-50 FPN trained on 48 geographically unseen tiles (`development_val`: 480 train + 96 val) → Blind evaluation on 66 disjoint tiles (`official_test`, 300 imgs, verified `roof_mask`).',
        '',
        '| Arm | Label Source / Corrector | Train Label IoU vs Orig GT | **Official Test IoU** | Δ vs Noisy (+pp) | Test F1 | Test Prec. | Test Rec. | Test BF1@2px | Oracle Gap Recovered |',
        '| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in rows:
        lm = r['label_meta']
        lq = lm['label_quality_vs_orig_gt']['iou'] * 100.0
        tm = r['official_test_300']
        tiou = tm['iou'] * 100.0
        delta = f'+{(tm["iou"] - noisy_iou)*100:.2f}' if (noisy_iou is not None and tm['iou'] >= noisy_iou) else (
            f'{(tm["iou"] - noisy_iou)*100:.2f}' if noisy_iou is not None else '—'
        )
        recov = '—'
        if noisy_iou is not None and oracle_iou is not None and oracle_iou > noisy_iou + 1e-4 and r['arm_name'].startswith('A'):
            recov = f'{(tm["iou"] - noisy_iou) / (oracle_iou - noisy_iou) * 100.0:.1f}%'
        lines.append(
            f'| `{r["arm_name"]}` | {lm["base_source"]} / {lm["resolved_corrector"]} | {lq:.2f}% | '
            f'**{tiou:.2f}%** | {delta} | {tm["f1"]*100:.2f}% | {tm["precision"]*100:.2f}% | '
            f'{tm["recall"]*100:.2f}% | {tm["bf1_2px"]*100:.2f}% | {recov} |'
        )
    md_path = work_root / 'DOWNSTREAM_SEG_REPORT.md'
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'>>> [SUMMARIZE OK] Wrote {md_path} ({len(rows)} arms)', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Downstream RGB Roof Segmentation Utility Suite')
    parser.add_argument('--arm', default=None)
    parser.add_argument('--base-source', choices=['noisy_75', 'orig_100'], default='noisy_75')
    parser.add_argument('--corrector', choices=['none', 'cascadepsp', 'x3', 'best_omni'], default='none')
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--bonai-ws', default=str(BONAI_WS_DEFAULT))
    parser.add_argument('--resnet50-ckpt', default=RESNET50_CKPT_DEFAULT)
    parser.add_argument('--bs', type=int, default=8)
    parser.add_argument('--eff-batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--min-epochs', type=int, default=15)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--max-epochs', type=int, default=40)
    parser.add_argument('--functional-test', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()

    wroot = Path(args.work_root)
    if args.arm:
        ckey = None if args.corrector == 'none' else args.corrector
        run_arm(
            args.arm,
            args.base_source,
            ckey,
            wroot,
            Path(args.bonai_ws),
            args.resnet50_ckpt,
            args.bs,
            args.eff_batch,
            args.lr,
            args.min_epochs,
            args.patience,
            args.max_epochs,
            args.functional_test,
        )
    if args.summarize:
        summarize(wroot)


if __name__ == '__main__':
    main()
