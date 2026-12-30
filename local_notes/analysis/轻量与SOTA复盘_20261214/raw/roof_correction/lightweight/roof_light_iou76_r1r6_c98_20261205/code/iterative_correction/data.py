"""全量公开地理划分，单图流式加载；起始输入始终含程序合成错误。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

try:
    from .common import PROJECT_ROOT, sha256
except ImportError:
    from common import PROJECT_ROOT, sha256

sys.path.insert(0, str(PROJECT_ROOT / 'roof_segmentation'))
from minimal_data import corrupt

MODES = ('shift', 'partial', 'missing', 'mixed')


def collate_episodes(items):
    """Workers return bounded NumPy batches, without filesystem-backed tensor IPC.

    This avoids ExFAT Unix-socket limitations during local QA. The parent alone
    creates/pins the tensors; no CUDA state enters data-loading workers.
    """
    result = {name: np.stack([item[name].numpy() for item in items])
              for name in ('rgb', 'initial', 'reference', 'valid')}
    result.update({name: [item[name] for item in items] for name in ('mode', 'source')})
    return result


def materialize_batch(batch, pin_memory=False):
    result = dict(batch)
    for name in ('rgb', 'initial', 'reference', 'valid'):
        value = torch.from_numpy(result[name]) if isinstance(result[name], np.ndarray) else result[name]
        result[name] = value.pin_memory() if pin_memory and not value.is_pinned() else value
    return result


def corrupt_input(instances, valid, rng, mode):
    reference = instances > 0
    prior, events = corrupt(instances, rng, mode, (6, 24))
    if not np.any(((prior >= .5) != reference) & valid):
        coordinates = np.argwhere(valid)
        if not len(coordinates):
            raise ValueError('裁片没有可监督像素')
        y, x = coordinates[int(rng.integers(len(coordinates)))]
        side = int(rng.integers(8, 25))
        y0, x0 = max(0, int(y) - side // 2), max(0, int(x) - side // 2)
        prior[y0:y0 + side, x0:x0 + side] = ~reference[y0:y0 + side, x0:x0 + side]
        events = [*events, {'action': 'explicit_flip_rectangle_fallback', 'xywh': [x0, y0, side, side]}]
    if not np.any(((prior >= .5) != reference) & valid):
        raise AssertionError('人为改错后必须至少有一个有效像素发生错误')
    return prior.astype(np.float32), events


class RoofEpisodes(Dataset):
    def __init__(self, cache, split, config, epoch=0, training=True, include_clean=True):
        self.cache = Path(cache)
        self.manifest = json.loads((self.cache / 'manifest.json').read_text(encoding='utf-8'))
        self.records = self.manifest['splits'][split]
        self.config, self.epoch, self.training = config, epoch, training
        self.repeats = config['train_crops_per_image'] if training else config['validation_crops_per_image']
        self.modes = MODES if training or not include_clean else (*MODES, 'clean')

    def __len__(self):
        return len(self.records) * self.repeats * (1 if self.training else len(self.modes))

    def __getitem__(self, index):
        if self.training:
            image_index, crop_index = divmod(index, self.repeats)
            seed = self.config['seed'] + self.epoch * 10000019 + index * 107
            rng = np.random.default_rng(seed)
            mode = MODES[int(rng.integers(len(MODES)))]
        else:
            crop_slot, mode_index = divmod(index, len(self.modes))
            image_index, crop_index = divmod(crop_slot, self.repeats)
            # A given validation image/crop uses the identical RGB crop in all modes.
            seed = self.config['validation_seed'] + image_index * 1009 + crop_index * 107
            rng = np.random.default_rng(seed)
            mode = self.modes[mode_index]
        record = self.records[image_index]
        with np.load(self.cache / record['cache_file']) as arrays:
            instances = arrays['instances'].copy()
            valid = arrays['valid'].astype(bool)
            centers = arrays['centers']
        with Image.open(PROJECT_ROOT / 'datasets/BONAI' / record['image']) as image:
            rgb = np.asarray(image.convert('RGB'))
        height, width = instances.shape
        side = self.config['patch_size']
        if min(height, width) < side:
            raise ValueError('影像小于原生裁片边长，不进行隐式缩放')
        if len(centers) and crop_index % 4 != 3:
            cx, cy = centers[int(rng.integers(len(centers)))]
            cx, cy = cx + rng.uniform(-side / 4, side / 4), cy + rng.uniform(-side / 4, side / 4)
        else:
            cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        x = int(np.clip(cx - side / 2, 0, width - side))
        y = int(np.clip(cy - side / 2, 0, height - side))
        rgb = rgb[y:y + side, x:x + side]
        instances = instances[y:y + side, x:x + side]
        valid = valid[y:y + side, x:x + side]
        reference = (instances > 0).astype(np.float32)
        if mode == 'clean':
            prior, events = reference.copy(), []
        else:
            corruption_rng = np.random.default_rng(seed + 9000001 + MODES.index(mode) * 101)
            prior, events = corrupt_input(instances, valid, corruption_rng, mode)
        flip_x, flip_y = self.training and rng.random() < .5, self.training and rng.random() < .5
        def augment(array):
            if flip_x:
                array = array[:, ::-1]
            if flip_y:
                array = array[::-1]
            return array.copy()
        provenance = {'image': record['image'], 'group': record['group'],
                      'image_id': record['image_id'], 'crop_xywh': [x, y, side, side],
                      'mode': mode, 'seed': seed, 'events': events,
                      'flip_x': bool(flip_x), 'flip_y': bool(flip_y)}
        return {'rgb': torch.from_numpy(augment(rgb).transpose(2, 0, 1)).float() / 255.,
                'initial': torch.from_numpy(augment(prior))[None],
                'reference': torch.from_numpy(augment(reference))[None],
                'valid': torch.from_numpy(augment(valid))[None].float(),
                'mode': mode, 'source': json.dumps(provenance, ensure_ascii=False)}


def verify_cache(cache):
    cache = Path(cache)
    manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['official_test_used']:
        raise ValueError('训练缓存不能含官方测试集')
    for relative, expected in manifest['source_hashes'].items():
        if sha256(PROJECT_ROOT / relative) != expected:
            raise ValueError(f'公开划分或屋顶协议发生变化: {relative}')
    groups = []
    for split in ('train', 'validation'):
        groups.append({row['group'] for row in manifest['splits'][split]})
        for row in manifest['splits'][split]:
            if sha256(cache / row['cache_file']) != row['cache_sha256']:
                raise ValueError(f'缓存校验失败: {row["cache_file"]}')
            if sha256(PROJECT_ROOT / 'datasets/BONAI' / row['image']) != row['image_sha256']:
                raise ValueError(f'公开影像校验失败: {row["image"]}')
    if groups[0] & groups[1]:
        raise ValueError('训练和验证地理组重叠')
    return manifest
