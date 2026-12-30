"""三数据集（BONAI + WHU + Inria）与双档输入交并比（重度 ~54.5% + 轻中度 ~85%）评估数据加载器。

- BONAI：严格复用 light_correction.mild_corrupt.DualTierRoofEpisodes 与既有地理分组缓存（官方 300 测试集零读取）；
- WHU：官方 test 集（512×512），按连通域提取单栋建筑实例，同口径确定性生成 severe + mild85 + clean 跨数据集测试；
- Inria：标准 5 城留出集（austin/chicago/kitsap/tyrol-w/vienna 各取 1..5 号图），固定种子裁 1024×1024 含建筑区块，同口径生成 severe + mild85 + clean 跨城零样本测试。
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label as cc_label
import torch
from torch.utils.data import Dataset

from light_correction.mild_corrupt import (
    MODES,
    DualTierRoofEpisodes,
    compute_instance_center_target,
    corrupt_mild_85,
)

Image.MAX_IMAGE_PIXELS = None
INRIA_VAL_CITIES = ('austin', 'chicago', 'kitsap', 'tyrol-w', 'vienna')


class DualTierMixedTrainEpisodes(DualTierRoofEpisodes):
    """BONAI 双档混合训练数据集（默认 20% 未改坏原标 + 40% 轻中度 ~85% + 40% 重度 ~54.5%）。

    仅在 BONAI 公开训练集上训练，WHU / Inria 保留为纯粹零样本跨库/跨城测试集。
    """

    def __init__(
        self,
        cache: str | Path,
        project_root: str | Path,
        settings: dict,
        corrupt_severe_fn,
        epoch: int = 0,
        clean_prob: float = 0.20,
        mild85_prob: float = 0.40,
        severe_prob: float = 0.40,
        excluded_groups: list[str] | tuple[str, ...] = (),
        return_center_target: bool = False,
    ):
        total_p = float(clean_prob) + float(mild85_prob) + float(severe_prob)
        if abs(total_p - 1.0) > 1e-5:
            raise ValueError(f'clean_prob + mild85_prob + severe_prob 必须等于 1.0，当前为 {total_p}')
        super().__init__(
            cache=cache,
            project_root=project_root,
            split='train',
            settings=settings,
            corrupt_severe_fn=corrupt_severe_fn,
            epoch=epoch,
            training=True,
            include_clean=True,
            severity='severe',
            clean_every=0,
            excluded_groups=excluded_groups,
            allowed_groups=None,
            return_center_target=return_center_target,
        )
        self.clean_prob = float(clean_prob)
        self.mild85_prob = float(mild85_prob)
        self.severe_prob = float(severe_prob)

    def __getitem__(self, pos: int) -> dict:
        original = self.indices[pos]
        image_index, crop_index = divmod(original, self.repeats)
        seed = self.settings['seed'] + self.epoch * 10000019 + original * 107
        rng = np.random.default_rng(seed)
        mode = MODES[int(rng.integers(len(MODES)))]

        record = self.records[image_index]
        with np.load(self.cache / record['cache_file']) as arrays:
            instances = arrays['instances'].copy()
            valid = arrays['valid'].astype(bool)
            centers = arrays['centers']
        with Image.open(self.project_root / 'datasets/BONAI' / record['image']) as img:
            rgb = np.asarray(img.convert('RGB'))

        height, width = instances.shape
        side = self.settings['patch_size']
        if min(height, width) < side:
            raise ValueError('影像小于原生裁片边长')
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

        # 严格分层周期轮转，确保每轮训练精确达到 20% clean / 40% mild85 / 40% severe 且跨轮覆盖每张图
        slot = (original + self.epoch * 13) % 100
        clean_cut = int(round(self.clean_prob * 100.0))
        mild_cut = clean_cut + int(round(self.mild85_prob * 100.0))
        if slot < clean_cut:
            prior = reference.copy()
            mode = 'clean'
            tier = 'clean'
        else:
            c_rng = np.random.default_rng(seed + 9000001 + MODES.index(mode) * 101)
            if slot < mild_cut:
                prior, _ = corrupt_mild_85(instances, valid, c_rng, mode)
                tier = 'mild85'
            else:
                prior, _ = self.corrupt_severe_fn(instances, valid, c_rng, mode)
                tier = 'severe'

        center_t = compute_instance_center_target(instances) if self.return_center_target else None

        flip_x = bool(rng.random() < 0.5)
        flip_y = bool(rng.random() < 0.5)

        def aug(arr: np.ndarray) -> np.ndarray:
            if flip_x:
                arr = arr[:, ::-1]
            if flip_y:
                arr = arr[::-1]
            return arr.copy()

        item = {
            'rgb': torch.from_numpy(aug(rgb).transpose(2, 0, 1)).float() / 255.0,
            'initial': torch.from_numpy(aug(prior))[None],
            'reference': torch.from_numpy(aug(reference))[None],
            'valid': torch.from_numpy(aug(valid))[None].float(),
            'mode': mode,
            'source': json.dumps(
                {'image': record['image'], 'group': record['group'], 'mode': mode, 'severity': tier},
                ensure_ascii=False,
            ),
        }
        if center_t is not None:
            item['center_target'] = torch.from_numpy(aug(center_t))[None]
        return item


class ExternalRoofEvalDataset(Dataset):
    """WHU / Inria 跨数据集双档（severe / mild85）确定性评估集。"""

    def __init__(
        self,
        dataset_name: str,
        root_dir: str | Path,
        corrupt_severe_fn,
        severity: str = 'severe',
        seed: int = 20261203,
        max_samples: int = 200,
    ):
        if severity not in ('severe', 'mild85'):
            raise ValueError('severity 必须为 severe 或 mild85')
        self.dataset_name = dataset_name.lower()
        self.root_dir = Path(root_dir)
        self.corrupt_severe_fn = corrupt_severe_fn
        self.severity = severity
        self.seed = int(seed)
        self.modes = (*MODES, 'clean')
        self.entries = self._index_entries(max_samples=max_samples)

    def _index_entries(self, max_samples: int) -> list[dict]:
        entries: list[dict] = []
        if self.dataset_name == 'whu':
            imgs = sorted(glob.glob(str(self.root_dir / 'test' / 'Image' / '*')))
            imgs = [p for p in imgs if not Path(p).name.startswith('._')]
            # 确定性过滤出含建筑前景的瓦片，最多取 max_samples 张以平衡评估耗时与覆盖度
            rng = np.random.default_rng(self.seed)
            order = rng.permutation(len(imgs))
            for idx in order:
                ip = Path(imgs[int(idx)])
                mp = self.root_dir / 'test' / 'Mask' / ip.name
                if not mp.exists():
                    continue
                with Image.open(mp) as m_im:
                    arr = np.asarray(m_im)
                if arr.ndim == 3:
                    arr = arr[..., 0]
                if int((arr > 127).sum()) < 256:
                    continue
                entries.append({'image': str(ip), 'mask': str(mp), 'crop': None, 'city': 'christchurch'})
                if len(entries) >= max_samples:
                    break
        elif self.dataset_name == 'inria':
            img_dir = self.root_dir / 'data' / 'train' / 'images'
            gt_dir = self.root_dir / 'data' / 'train' / 'gt'
            # 标准 Inria 验证划分：每座城市 1..5 号大图，每张确定性采样 4 个 1024×1024 非空块（共最多 100 张 1024 块）
            for city in INRIA_VAL_CITIES:
                for num in range(1, 6):
                    ip = img_dir / f'{city}{num}.tif'
                    mp = gt_dir / f'{city}{num}.tif'
                    if not ip.exists() or not mp.exists():
                        continue
                    with Image.open(mp) as m_im:
                        gt_arr = np.asarray(m_im)
                    if gt_arr.ndim == 3:
                        gt_arr = gt_arr[..., 0]
                    h, w = gt_arr.shape
                    # 4 个固定不重叠象限中心 1024×1024 裁片
                    coords = [(512, 512), (512, w - 1536), (h - 1536, 512), (h - 1536, w - 1536)]
                    for y0, x0 in coords:
                        y0 = max(0, min(y0, h - 1024))
                        x0 = max(0, min(x0, w - 1024))
                        sub = gt_arr[y0 : y0 + 1024, x0 : x0 + 1024]
                        if int((sub > 127).sum()) < 1024:
                            continue
                        entries.append({'image': str(ip), 'mask': str(mp), 'crop': (y0, x0, 1024), 'city': city})
                        if len(entries) >= max_samples:
                            return entries
        else:
            raise ValueError(f'不支持的外部数据集: {self.dataset_name}')
        return entries

    def __len__(self) -> int:
        return len(self.entries) * len(self.modes)

    def __getitem__(self, idx: int) -> dict:
        entry_idx, mode_idx = divmod(idx, len(self.modes))
        mode = self.modes[mode_idx]
        ent = self.entries[entry_idx]

        with Image.open(ent['image']) as im:
            if ent['crop'] is not None:
                y0, x0, side = ent['crop']
                im = im.crop((x0, y0, x0 + side, y0 + side))
            rgb = np.asarray(im.convert('RGB'))
        with Image.open(ent['mask']) as mk:
            if ent['crop'] is not None:
                y0, x0, side = ent['crop']
                mk = mk.crop((x0, y0, x0 + side, y0 + side))
            gt = np.asarray(mk)
        if gt.ndim == 3:
            gt = gt[..., 0]

        fg = gt > 127
        instances, _ = cc_label(fg)
        instances = instances.astype(np.int32)
        valid = np.ones_like(fg, dtype=bool)
        reference = fg.astype(np.float32)

        if mode == 'clean':
            prior = reference.copy()
        else:
            c_rng = np.random.default_rng(self.seed + entry_idx * 1009 + mode_idx * 97)
            if self.severity == 'mild85':
                prior, _ = corrupt_mild_85(instances, valid, c_rng, mode)
            else:
                prior, _ = self.corrupt_severe_fn(instances, valid, c_rng, mode)

        return {
            'rgb': torch.from_numpy(rgb.copy().transpose(2, 0, 1)).float() / 255.0,
            'initial': torch.from_numpy(prior.copy())[None],
            'reference': torch.from_numpy(reference.copy())[None],
            'valid': torch.from_numpy(valid.copy())[None].float(),
            'mode': mode,
            'source': json.dumps(
                {'dataset': self.dataset_name, 'image': Path(ent['image']).name, 'city': ent['city'], 'mode': mode, 'severity': self.severity},
                ensure_ascii=False,
            ),
        }
