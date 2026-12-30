"""双档输入交并比数据生成（原重度 ~54.5% 档 + 新增轻中度 ~85% 档）与单栋实例屋顶中心峰真值。

严格不修改任何已有数据缓存、旧版 data.py 或公开标注；仅通过独立包装器在内存生成轻中度扰乱与实例内距离场。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
from torch.utils.data import Dataset

MODES = ('shift', 'partial', 'missing', 'mixed')


def _translate(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = mask.shape
    result = np.zeros_like(mask)
    if abs(dx) >= width or abs(dy) >= height:
        return result
    x0, x1 = max(0, dx), min(width, width + dx)
    y0, y1 = max(0, dy), min(height, height + dy)
    result[y0:y1, x0:x1] = mask[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    return result


def corrupt_mild_85(instances: np.ndarray, valid: np.ndarray, rng: np.random.Generator, mode: str) -> tuple[np.ndarray, list]:
    """轻中度错标档（四类改错平均输入屋顶交并比精准校准在 ~85%，贴近真实历史矢量/粗分割）。"""
    reference = instances > 0
    if mode == 'clean':
        return reference.astype(np.float32), []
    if mode not in MODES:
        raise ValueError(f'未知错标模式: {mode}')

    ids = np.unique(instances)
    ids = ids[ids > 0]
    result = np.zeros_like(instances, dtype=bool)
    events = []

    # 针对各模式独立设定中轻度强度（对齐 BONAI 1024 审核集 75.29% 同口径基线）
    keep_by_mode = {
        'shift': 0.63,
        'partial': 0.42,
        'missing': 0.76,
        'mixed': 0.66,
    }
    keep_prob = keep_by_mode[mode]
    common_shift = rng.random() < 0.5

    def sample_shift() -> tuple[int, int]:
        return (
            int(rng.integers(5, 16)) * int(rng.choice([-1, 1])),
            int(rng.integers(5, 16)) * int(rng.choice([-1, 1])),
        )

    gdx, gdy = sample_shift()
    forced_idx = int(rng.integers(len(ids))) if len(ids) > 0 else -1

    for idx, instance_id in enumerate(ids):
        mask = instances == instance_id
        action = mode if mode != 'mixed' else str(rng.choice(['shift', 'partial', 'missing']))
        if idx != forced_idx and rng.random() < keep_prob:
            action = 'clean'
        if action == 'shift':
            dx, dy = (gdx, gdy) if common_shift else sample_shift()
            mask = _translate(mask, dx, dy)
            events.append({'instance': int(instance_id), 'action': action, 'dx': dx, 'dy': dy})
        elif action == 'missing':
            mask = np.zeros_like(mask)
            events.append({'instance': int(instance_id), 'action': action})
        elif action == 'partial':
            ys, xs = np.where(mask)
            axis = int(rng.integers(2))
            vals = xs if axis == 0 else ys
            frac = float(rng.uniform(0.30, 0.55))
            keep_low = bool(rng.random() < 0.5)
            cut = int(np.quantile(vals, 1.0 - frac if keep_low else frac))
            yy, xx = np.indices(mask.shape)
            coords = xx if axis == 0 else yy
            mask = mask & (coords <= cut if keep_low else coords >= cut)
            events.append({'instance': int(instance_id), 'action': action, 'axis': axis, 'cut': cut})
        result |= mask

    prior = result.astype(np.float32)
    if not np.any(((prior >= 0.5) != reference) & valid):
        coords = np.argwhere(valid)
        if not len(coords):
            raise ValueError('裁片没有可监督像素')
        y, x = coords[int(rng.integers(len(coords)))]
        side = int(rng.integers(6, 15))
        y0, x0 = max(0, int(y) - side // 2), max(0, int(x) - side // 2)
        prior[y0 : y0 + side, x0 : x0 + side] = (~reference[y0 : y0 + side, x0 : x0 + side]).astype(np.float32)
        events.append({'action': 'mild_fallback_flip', 'xywh': [x0, y0, side, side]})
    return prior, events


def compute_prior_inst_ids(
    instances: np.ndarray,
    events: list[dict],
    prior: np.ndarray,
) -> np.ndarray:
    """根据合成错标 events 重建每个先验前景像素对应的原始真值实例 ID（仅用于训练期单栋 ROI 精准消歧监督，推理期零使用）。"""
    pid = np.where(prior >= 0.5, instances, 0).astype(np.int32)
    if not events:
        return pid
    for ev in events:
        act = ev.get('action')
        if act == 'shift' and 'instance' in ev:
            iid = int(ev['instance'])
            dx, dy = int(ev['dx']), int(ev['dy'])
            gt_m = instances == iid
            sh_m = _translate(gt_m, dx, dy)
            # 将偏移后的先验像素精确标回其真实 ID iid
            pid[sh_m & (prior >= 0.5)] = iid
        elif act == 'missing' and 'instance' in ev:
            iid = int(ev['instance'])
            pid[pid == iid] = 0
    return pid


def compute_shift_gt_s4(
    instances: np.ndarray,
    events: list[dict],
    prior: np.ndarray,
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """根据合成错标 events 构造训练期逐实例显式刚体复位监督（推理期完全不用，零泄漏）。

    返回 (shift_target_s4 [2, Hs, Ws], shift_active_s4 [1, Hs, Ws], shift_weight_s4 [1, Hs, Ws])：
    - 被平移建筑（含其当前移位区与目标复位区）：target=(-dx, -dy)，active=1.0，weight=1.0；
    - 未移位现有建筑：target=(0, 0)，active=0.0，weight=0.5（教门控保持不动）。
    """
    h, w = instances.shape
    sh, sw = h // stride, w // stride
    target = np.zeros((2, sh, sw), dtype=np.float32)
    active = np.zeros((1, sh, sw), dtype=np.float32)
    prior_s4 = (prior.reshape(sh, stride, sw, stride).mean(axis=(1, 3)) >= 0.25)
    weight = (prior_s4.astype(np.float32) * 0.5)[None]

    if not events:
        return target, active, weight

    for ev in events:
        if ev.get('action') != 'shift':
            continue
        iid = int(ev['instance'])
        dx, dy = int(ev['dx']), int(ev['dy'])
        gt_mask = instances == iid
        if not gt_mask.any():
            continue
        sh_mask = _translate(gt_mask, dx, dy)
        both = gt_mask | sh_mask
        both_s4 = both.reshape(sh, stride, sw, stride).any(axis=(1, 3))
        target[0, both_s4] = float(-dx)
        target[1, both_s4] = float(-dy)
        active[0, both_s4] = 1.0
        weight[0, both_s4] = 1.0
    return target, active, weight


def compute_instance_center_target(instances: np.ndarray) -> np.ndarray:
    """利用 BONAI 公开单栋实例多边形 ID 图计算逐栋归一化内距离中心峰真值 (边缘0 -> 屋顶芯1)。

    逐实例在紧密外接框内做 EDT 再逐像素取 max，确保紧邻粘连的两栋屋顶拥有各自独立中心峰。
    """
    h, w = instances.shape
    out = np.zeros((h, w), dtype=np.float32)
    ids = np.unique(instances)
    ids = ids[ids > 0]
    for iid in ids:
        ys, xs = np.where(instances == iid)
        if len(ys) == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = (instances[y0:y1, x0:x1] == iid)
        # 四周补 1 圈 0，避免贴裁片边界的屋顶内距离畸变
        padded = np.pad(sub, 1, mode='constant', constant_values=False)
        dist = distance_transform_edt(padded)[1:-1, 1:-1].astype(np.float32)
        mx = float(dist.max())
        if mx > 0.0:
            dist /= mx
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], dist)
    return out


class DualTierRoofEpisodes(Dataset):
    """兼容既有 BONAI 缓存目录的双档数据集（支持 severe / mild85 与可选实例中心峰监督）。"""

    def __init__(
        self,
        cache: str | Path,
        project_root: str | Path,
        split: str,
        settings: dict,
        corrupt_severe_fn,
        epoch: int = 0,
        training: bool = True,
        include_clean: bool = True,
        severity: str = 'severe',
        clean_every: int = 4,
        excluded_groups: list[str] | tuple[str, ...] = (),
        allowed_groups: set[str] | None = None,
        return_center_target: bool = False,
        return_shift_target: bool = False,
        return_instances: bool = False,
    ):
        if severity not in ('severe', 'mild85'):
            raise ValueError('severity 必须为 severe 或 mild85')
        self.cache = Path(cache)
        self.project_root = Path(project_root)
        self.manifest = json.loads((self.cache / 'manifest.json').read_text(encoding='utf-8'))
        raw_records = self.manifest['splits'][split]
        self.settings = settings
        self.corrupt_severe_fn = corrupt_severe_fn
        self.epoch = int(epoch)
        self.training = bool(training)
        self.severity = severity
        self.clean_every = int(clean_every)
        self.return_center_target = bool(return_center_target)
        self.return_shift_target = bool(return_shift_target)
        self.return_instances = bool(return_instances)
        self.repeats = settings['train_crops_per_image'] if training else settings['validation_crops_per_image']
        self.modes = MODES if training or not include_clean else (*MODES, 'clean')

        excluded = set(excluded_groups)
        self.records = raw_records
        total_raw = len(raw_records) * self.repeats * (1 if self.training else len(self.modes))
        self.indices: list[int] = []
        for idx in range(total_raw):
            if self.training:
                img_idx = idx // self.repeats
            else:
                img_idx = (idx // len(self.modes)) // self.repeats
            grp = raw_records[img_idx]['group']
            if grp in excluded:
                continue
            if allowed_groups is not None and grp not in allowed_groups:
                continue
            self.indices.append(idx)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict:
        original = self.indices[pos]
        if self.training:
            image_index, crop_index = divmod(original, self.repeats)
            seed = self.settings['seed'] + self.epoch * 10000019 + original * 107
            rng = np.random.default_rng(seed)
            mode = MODES[int(rng.integers(len(MODES)))]
        else:
            crop_slot, mode_index = divmod(original, len(self.modes))
            image_index, crop_index = divmod(crop_slot, self.repeats)
            seed = self.settings['validation_seed'] + image_index * 1009 + crop_index * 107
            rng = np.random.default_rng(seed)
            mode = self.modes[mode_index]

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

        is_train_clean = self.training and self.clean_every > 0 and ((original + self.epoch) % self.clean_every == 0)
        if mode == 'clean' or is_train_clean:
            prior = reference.copy()
            events = []
            mode = 'clean'
        else:
            c_rng = np.random.default_rng(seed + 9000001 + MODES.index(mode) * 101)
            if self.severity == 'mild85':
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

        item = {
            'rgb': torch.from_numpy(aug(rgb).transpose(2, 0, 1)).float() / 255.0,
            'initial': torch.from_numpy(aug(prior))[None],
            'reference': torch.from_numpy(aug(reference))[None],
            'valid': torch.from_numpy(aug(valid))[None].float(),
            'mode': mode,
            'source': json.dumps(
                {'image': record['image'], 'group': record['group'], 'mode': mode, 'severity': self.severity},
                ensure_ascii=False,
            ),
        }
        if center_t is not None:
            item['center_target'] = torch.from_numpy(aug(center_t))[None]
        if shift_pack is not None:
            st, sa, sw = shift_pack
            st_a = aug_chw(st)
            if flip_x:
                st_a[0] = -st_a[0]
            if flip_y:
                st_a[1] = -st_a[1]
            item['shift_target_s4'] = torch.from_numpy(st_a)
            item['shift_active_s4'] = torch.from_numpy(aug_chw(sa))
            item['shift_weight_s4'] = torch.from_numpy(aug_chw(sw))
        if self.return_instances and prior_iids is not None:
            item['gt_instances'] = torch.from_numpy(aug(instances).astype(np.int32))
            item['prior_inst_ids'] = torch.from_numpy(aug(prior_iids).astype(np.int32))
        return item


def collate_lite_episodes(items: list[dict]) -> dict:
    keys = ['rgb', 'initial', 'reference', 'valid']
    for opt_k in ('center_target', 'shift_target_s4', 'shift_active_s4', 'shift_weight_s4', 'gt_instances', 'prior_inst_ids'):
        if opt_k in items[0]:
            keys.append(opt_k)
    out = {k: np.stack([it[k].numpy() for it in items]) for k in keys}
    out['mode'] = [it['mode'] for it in items]
    out['source'] = [it['source'] for it in items]
    return out
