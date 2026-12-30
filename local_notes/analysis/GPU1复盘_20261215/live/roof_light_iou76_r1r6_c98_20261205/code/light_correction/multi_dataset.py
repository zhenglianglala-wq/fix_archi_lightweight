"""三数据集（BONAI + WHU + Inria）× 双档输入交并比（重度 ~54.5% + 轻中度 ~85%）统一数据管线。

严格地理/官方划分与防泄漏约定：
1. BONAI: 沿用项目既有地理分组（train 2412 / 校准 288 / 审核 300，排除运动场组，官方 test 300 零读取）；
2. WHU: 沿用官方划分（train 5732 / val 1228 抽 300 张含建筑图作开发审核；官方 test 1228 零读取）；
3. Inria: 沿用论文官方 5 城市标准划分（每城 6-36 共 155 张 5000x5000 大图作训练；每城 1-5 共 25 张大图切 300 张 1024 含建筑块作开发审核）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label as cc_label
import torch
from torch.utils.data import Dataset

from .mild_corrupt import MODES, compute_instance_center_target, compute_prior_inst_ids, compute_shift_gt_s4, corrupt_mild_85

_CC_STRUCT = np.ones((3, 3), dtype=np.int32)


def binary_to_instances(mask_bool: np.ndarray) -> np.ndarray:
    """将二值建筑屋顶掩膜通过 8 邻域连通域拆分为逐栋实例 ID 图（供按栋偏移/漏标/缺损与中心峰计算）。"""
    inst, _ = cc_label(mask_bool, structure=_CC_STRUCT)
    return inst.astype(np.int32)


def prepare_whu_inria(
    dataset_root: str | Path,
    out_dir: str | Path,
    whu_val_limit: int = 300,
    inria_val_limit: int = 300,
    min_fg_pixels: int = 256,
    seed: int = 20261203,
) -> dict:
    """一次性预处理 WHU + Inria 跨库测试审核清单（仅处理验证/测试块，不切训练集，约 0.6GB / 15 秒完成）。"""
    ds_root = Path(dataset_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'whu_inria_eval_manifest.json'
    if manifest_path.exists():
        print(f'=== Reuse existing eval manifest: {manifest_path} ===', flush=True)
        return json.loads(manifest_path.read_text(encoding='utf-8'))

    # 1. WHU: 从官方 val (1228) 筛选含建筑图均匀抽 300 张作跨库测试审核（不读取 train）
    whu_val_all = []
    for img_p in sorted((ds_root / 'WHU/val/Image').glob('*.png')):
        msk_p = ds_root / 'WHU/val/Mask' / img_p.name
        if not msk_p.exists():
            continue
        fg = int((np.asarray(Image.open(msk_p)) > 0).sum())
        if fg >= min_fg_pixels:
            whu_val_all.append({'image': str(img_p), 'mask': str(msk_p), 'fg_pixels': fg, 'dataset': 'whu'})

    if len(whu_val_all) > whu_val_limit:
        pick = np.linspace(0, len(whu_val_all) - 1, whu_val_limit, dtype=int)
        whu_val_items = [whu_val_all[i] for i in pick]
    else:
        whu_val_items = whu_val_all
    print(f'[WHU eval] val_fg={len(whu_val_all)} -> selected={len(whu_val_items)}', flush=True)

    # 2. Inria: 仅处理论文标准验证 25 张大图（每城编号 1-5），均匀切出 300 张 1024x1024 跨城测试块
    inria_val_dir_im = out / 'inria_val_1024/images'
    inria_val_dir_gt = out / 'inria_val_1024/masks'
    inria_val_dir_im.mkdir(parents=True, exist_ok=True)
    inria_val_dir_gt.mkdir(parents=True, exist_ok=True)

    inria_val_candidates = []
    for img_p in sorted((ds_root / 'Inria/data/train/images').glob('*.tif')):
        gt_p = ds_root / 'Inria/data/train/gt' / img_p.name
        if not gt_p.exists():
            continue
        stem = img_p.stem
        digits = ''.join(ch for ch in stem if ch.isdigit())
        city = ''.join(ch for ch in stem if ch.isalpha())
        if not (1 <= int(digits) <= 5):
            continue

        rgb = np.asarray(Image.open(img_p).convert('RGB'))
        gt = (np.asarray(Image.open(gt_p)) >= 128)
        coords = [(y, x) for y in (0, 1248, 2496, 3744) for x in (0, 1248, 2496, 3744)]
        for ci, (y0, x0) in enumerate(coords):
            sub_gt = gt[y0 : y0 + 1024, x0 : x0 + 1024]
            fg = int(sub_gt.sum())
            if fg < min_fg_pixels * 2:
                continue
            fname = f'{stem}_v{ci:02d}.png'
            im_out = inria_val_dir_im / fname
            gt_out = inria_val_dir_gt / fname
            if not im_out.exists():
                Image.fromarray(rgb[y0 : y0 + 1024, x0 : x0 + 1024]).save(im_out, optimize=False)
            if not gt_out.exists():
                Image.fromarray((sub_gt.astype(np.uint8) * 255)).save(gt_out, optimize=False)
            inria_val_candidates.append({
                'image': str(im_out),
                'mask': str(gt_out),
                'city': city,
                'fg_pixels': fg,
                'dataset': 'inria',
            })

    by_city: dict[str, list[dict]] = {}
    for it in inria_val_candidates:
        by_city.setdefault(it['city'], []).append(it)
    per_city = max(1, inria_val_limit // max(len(by_city), 1))
    inria_val_items = []
    for city in sorted(by_city):
        c_list = by_city[city]
        if len(c_list) > per_city:
            pick = np.linspace(0, len(c_list) - 1, per_city, dtype=int)
            inria_val_items.extend(c_list[i] for i in pick)
        else:
            inria_val_items.extend(c_list)
    print(f'[Inria eval] val_1024_all={len(inria_val_candidates)} -> selected={len(inria_val_items)} across {len(by_city)} cities', flush=True)

    manifest = {
        'seed': seed,
        'scope': 'eval_only_zero_shot_cross_dataset',
        'whu_val': whu_val_items,
        'inria_val': inria_val_items,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'=== Saved cross-dataset eval manifest: {manifest_path} ===', flush=True)
    return manifest


class ImageMaskRoofEpisodes(Dataset):
    """通用影像+二值掩膜屋顶纠错数据集（支持 WHU 512 与 Inria 512/1024，支持双档与实例中心峰）。"""

    def __init__(
        self,
        items: list[dict],
        corrupt_severe_fn,
        seed: int = 20261202,
        epoch: int = 0,
        training: bool = True,
        severity: str = 'severe',  # 'severe' | 'mild85' | 'mixed_dual'
        include_clean: bool = True,
        clean_ratio: float = 0.20,
        mild_ratio: float = 0.40,
        return_center_target: bool = False,
        return_shift_target: bool = False,
        return_phys_dummy: bool = False,
        return_instances: bool = False,
        patch_size: int | None = None,
        max_samples_per_epoch: int | None = None,
    ):
        self.all_items = items
        self.corrupt_severe_fn = corrupt_severe_fn
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.training = bool(training)
        self.severity = severity
        self.clean_ratio = float(clean_ratio)
        self.mild_ratio = float(mild_ratio)
        self.return_center_target = bool(return_center_target)
        self.return_shift_target = bool(return_shift_target)
        self.return_phys_dummy = bool(return_phys_dummy)
        self.return_instances = bool(return_instances)
        self.patch_size = int(patch_size) if patch_size is not None else None
        self.modes = MODES if training or not include_clean else (*MODES, 'clean')

        if self.training and max_samples_per_epoch and len(items) > max_samples_per_epoch:
            rng = np.random.default_rng(self.seed + self.epoch * 7919)
            sel = rng.choice(len(items), size=max_samples_per_epoch, replace=False)
            self.items = [items[int(i)] for i in sorted(sel)]
        else:
            self.items = items

    def __len__(self) -> int:
        return len(self.items) * (1 if self.training else len(self.modes))

    def __getitem__(self, index: int) -> dict:
        if self.training:
            item_idx = index
            sample_seed = self.seed + self.epoch * 10000019 + item_idx * 131
            rng = np.random.default_rng(sample_seed)
            u = rng.random()
            if self.severity == 'mixed_dual':
                if u < self.clean_ratio:
                    mode, sev = 'clean', 'clean'
                elif u < self.clean_ratio + self.mild_ratio:
                    mode, sev = MODES[int(rng.integers(len(MODES)))], 'mild85'
                else:
                    mode, sev = MODES[int(rng.integers(len(MODES)))], 'severe'
            else:
                if u < self.clean_ratio:
                    mode, sev = 'clean', 'clean'
                else:
                    mode, sev = MODES[int(rng.integers(len(MODES)))], self.severity
        else:
            item_idx, mode_idx = divmod(index, len(self.modes))
            sample_seed = self.seed + 777 + item_idx * 1009
            rng = np.random.default_rng(sample_seed)
            mode = self.modes[mode_idx]
            sev = 'clean' if mode == 'clean' else self.severity

        rec = self.items[item_idx]
        with Image.open(rec['image']) as im:
            rgb = np.asarray(im.convert('RGB'))
        with Image.open(rec['mask']) as mk:
            mask_bool = np.asarray(mk) > 0
            if mask_bool.ndim == 3:
                mask_bool = mask_bool[..., 0]

        if self.training and self.patch_size is not None:
            h0, w0 = mask_bool.shape
            side = self.patch_size
            if h0 > side or w0 > side:
                y0 = int(rng.integers(0, max(h0 - side + 1, 1)))
                x0 = int(rng.integers(0, max(w0 - side + 1, 1)))
                rgb = rgb[y0 : y0 + side, x0 : x0 + side]
                mask_bool = mask_bool[y0 : y0 + side, x0 : x0 + side]

        instances = binary_to_instances(mask_bool)
        valid = np.ones(mask_bool.shape, dtype=bool)
        reference = mask_bool.astype(np.float32)

        if mode == 'clean':
            prior = reference.copy()
            events = []
        else:
            c_rng = np.random.default_rng(sample_seed + 9000001 + MODES.index(mode) * 101)
            if sev == 'mild85':
                prior, events = corrupt_mild_85(instances, valid, c_rng, mode)
            else:
                prior, events = self.corrupt_severe_fn(instances, valid, c_rng, mode)

        center_t = compute_instance_center_target(instances) if self.return_center_target else None
        shift_pack = compute_shift_gt_s4(instances, events, prior, stride=4) if self.return_shift_target else None
        prior_iids = compute_prior_inst_ids(instances, events, prior) if self.return_instances else None

        flip_x = self.training and (rng.random() < 0.5)
        flip_y = self.training and (rng.random() < 0.5)

        def aug(arr: np.ndarray) -> np.ndarray:
            if flip_x:
                arr = arr[:, ::-1]
            if flip_y:
                arr = arr[::-1]
            return arr.copy()

        def aug_chw(arr: np.ndarray) -> np.ndarray:
            if flip_x:
                arr = arr[..., ::-1]
            if flip_y:
                arr = arr[..., ::-1, :]
            return arr.copy()

        out = {
            'rgb': torch.from_numpy(aug(rgb).transpose(2, 0, 1)).float() / 255.0,
            'initial': torch.from_numpy(aug(prior))[None],
            'reference': torch.from_numpy(aug(reference))[None],
            'valid': torch.from_numpy(aug(valid))[None].float(),
            'mode': mode,
            'source': json.dumps({'dataset': rec.get('dataset', 'ext'), 'image': Path(rec['image']).name, 'mode': mode, 'severity': sev}, ensure_ascii=False),
        }
        if center_t is not None:
            out['center_target'] = torch.from_numpy(aug(center_t))[None]
        if shift_pack is not None:
            st, sa, sw = shift_pack
            st_a = aug_chw(st)
            if flip_x:
                st_a[0] = -st_a[0]
            if flip_y:
                st_a[1] = -st_a[1]
            out['shift_target_s4'] = torch.from_numpy(st_a)
            out['shift_active_s4'] = torch.from_numpy(aug_chw(sa))
            out['shift_weight_s4'] = torch.from_numpy(aug_chw(sw))
        if self.return_phys_dummy:
            s4_h, s4_w = mask_bool.shape[0] // 4, mask_bool.shape[1] // 4
            out['offset_s4'] = torch.zeros((2, s4_h, s4_w), dtype=torch.float32)
            out['facade_s4'] = torch.zeros((1, s4_h, s4_w), dtype=torch.float32)
            out['has_phys'] = torch.tensor([0.0], dtype=torch.float32)
            out['teacher_s4'] = torch.full((1, s4_h, s4_w), -1.0, dtype=torch.float32)
        if self.return_instances and prior_iids is not None:
            out['gt_instances'] = torch.from_numpy(aug(instances).astype(np.int32))
            out['prior_inst_ids'] = torch.from_numpy(aug(prior_iids).astype(np.int32))
        return out


class MixedDualSeverityBONAIEpisodes(Dataset):
    """BONAI 训练集多难度混合包装器（20% 未改坏 + 40% 轻中度 ~85% + 40% 重度 ~54.5%）。"""

    def __init__(
        self,
        cache: str | Path,
        project_root: str | Path,
        settings: dict,
        corrupt_severe_fn,
        epoch: int = 0,
        excluded_groups: list[str] | tuple[str, ...] = (),
        clean_ratio: float = 0.20,
        mild_ratio: float = 0.40,
        return_center_target: bool = False,
    ):
        self.cache = Path(cache)
        self.project_root = Path(project_root)
        self.manifest = json.loads((self.cache / 'manifest.json').read_text(encoding='utf-8'))
        self.records = self.manifest['splits']['train']
        self.settings = settings
        self.corrupt_severe_fn = corrupt_severe_fn
        self.epoch = int(epoch)
        self.clean_ratio = float(clean_ratio)
        self.mild_ratio = float(mild_ratio)
        self.return_center_target = bool(return_center_target)
        self.repeats = int(settings.get('bonai_train_crops_per_image', 1))

        excluded = set(excluded_groups)
        self.indices = [
            i for i in range(len(self.records) * self.repeats)
            if self.records[i // self.repeats]['group'] not in excluded
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict:
        original = self.indices[pos]
        image_index, crop_index = divmod(original, self.repeats)
        seed = self.settings['seed'] + self.epoch * 10000019 + original * 107
        rng = np.random.default_rng(seed)

        u = rng.random()
        if u < self.clean_ratio:
            mode, sev = 'clean', 'clean'
        elif u < self.clean_ratio + self.mild_ratio:
            mode, sev = MODES[int(rng.integers(len(MODES)))], 'mild85'
        else:
            mode, sev = MODES[int(rng.integers(len(MODES)))], 'severe'

        record = self.records[image_index]
        with np.load(self.cache / record['cache_file']) as arrays:
            instances = arrays['instances'].copy()
            valid = arrays['valid'].astype(bool)
            centers = arrays['centers']
        with Image.open(self.project_root / 'datasets/BONAI' / record['image']) as img:
            rgb = np.asarray(img.convert('RGB'))

        height, width = instances.shape
        side = self.settings['patch_size']
        if len(centers) and crop_index % 4 != 3:
            cx, cy = centers[int(rng.integers(len(centers)))]
            cx, cy = cx + rng.uniform(-side / 4, side / 4), cy + rng.uniform(-side / 4, side / 4)
        else:
            cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        x = int(np.clip(cx - side / 2, 0, width - side))
        y = int(np.clip(cy - side / 2, 0, height - side))

        rgb = rgb[y : y + side, x : x + side]
        instances = instances[y : y + side, x : x + side]
        valid = valid[y : y + side, x : x + side]
        reference = (instances > 0).astype(np.float32)

        if mode == 'clean':
            prior = reference.copy()
        else:
            c_rng = np.random.default_rng(seed + 9000001 + MODES.index(mode) * 101)
            if sev == 'mild85':
                prior, _ = corrupt_mild_85(instances, valid, c_rng, mode)
            else:
                prior, _ = self.corrupt_severe_fn(instances, valid, c_rng, mode)

        center_t = compute_instance_center_target(instances) if self.return_center_target else None
        flip_x = rng.random() < 0.5
        flip_y = rng.random() < 0.5

        def aug(arr: np.ndarray) -> np.ndarray:
            if flip_x:
                arr = arr[:, ::-1]
            if flip_y:
                arr = arr[::-1]
            return arr.copy()

        out = {
            'rgb': torch.from_numpy(aug(rgb).transpose(2, 0, 1)).float() / 255.0,
            'initial': torch.from_numpy(aug(prior))[None],
            'reference': torch.from_numpy(aug(reference))[None],
            'valid': torch.from_numpy(aug(valid))[None].float(),
            'mode': mode,
            'source': json.dumps({'dataset': 'bonai', 'image': record['image'], 'mode': mode, 'severity': sev}, ensure_ascii=False),
        }
        if center_t is not None:
            out['center_target'] = torch.from_numpy(aug(center_t))[None]
        return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    prepare_whu_inria(args.dataset_root, args.out_dir)
