"""Build isolated BONAI official_test (300 images, 1024x1024) roof_mask NPZ cache.

Strictly follows the verified BONAI roof_coco_source_policy:
- Uses `annotations/roof_coco/bonai_shanghai_xian_test.json` (derived from `roof_mask`, NOT footprint `segmentation`).
- Never modifies `prepared/native_full_v1` (trainval-only cache).
- Writes `prepared/official_test_v1/` with `splits["validation"]` holding all 300 test records so
  `DualTierRoofEpisodes(..., split='validation', severity='mild85', include_clean=True, training=False)`
  produces the exact same 300 x 5 = 1,500 deterministic official test episodes for every model.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def raster(segmentation, height: int, width: int) -> np.ndarray:
    if isinstance(segmentation, dict):
        encoded = dict(segmentation)
        if isinstance(encoded['counts'], list):
            encoded = mask_utils.frPyObjects(encoded, height, width)
        elif isinstance(encoded['counts'], str):
            encoded['counts'] = encoded['counts'].encode('ascii')
        if list(encoded['size']) != [height, width]:
            raise ValueError('Roof mask size mismatch with image')
    elif not segmentation:
        return np.zeros((height, width), bool)
    else:
        rings = segmentation if isinstance(segmentation[0], list) else [segmentation]
        encoded = mask_utils.merge(mask_utils.frPyObjects(rings, height, width))
    return mask_utils.decode(encoded).astype(bool)


def build_official_test_cache(bonai_ws: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / 'manifest.json'
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding='utf-8'))
        if m.get('official_test_used') is True and len(m.get('splits', {}).get('validation', [])) == 300:
            print(f'[OK] Official test cache already ready: {out_dir} (300 images)', flush=True)
            return out_dir

    split_path = bonai_ws / 'datasets/BONAI/splits/official_test.json'
    records = sorted(json.loads(split_path.read_text(encoding='utf-8')), key=lambda r: r['image'])
    assert len(records) == 300, f'Expected 300 official test images, got {len(records)}'
    for r in records:
        assert r['split'] == 'test', f'Non-test record in official_test.json: {r}'

    ann_path = bonai_ws / 'datasets/BONAI/annotations/roof_coco/bonai_shanghai_xian_test.json'
    coco = json.loads(ann_path.read_text(encoding='utf-8'))
    view_tag = coco.get('info', {}).get('bonai_local_view', '')
    assert 'roof segmentation' in view_tag, f'Refusing unverified annotation file (missing roof_mask view tag): {view_tag!r}'

    wanted = {r['image_id'] for r in records}
    by_image = defaultdict(list)
    for ann in coco['annotations']:
        if ann['image_id'] in wanted:
            by_image[ann['image_id']].append(ann)
    del coco

    manifest = {
        'version': 1,
        'reference': 'BONAI official_test (300 images, verified roof_mask policy, NOT footprint)',
        'official_test_used': True,
        'limit_per_split': None,
        'source_hashes': {
            'datasets/BONAI/splits/official_test.json': sha256_file(split_path),
            'datasets/BONAI/annotations/roof_coco/bonai_shanghai_xian_test.json': sha256_file(ann_path),
        },
        'splits': {'train': [], 'validation': []},
    }

    for idx, row in enumerate(records, start=1):
        img_path = bonai_ws / 'datasets/BONAI' / row['image']
        assert img_path.exists(), f'Missing official test image: {img_path}'
        with Image.open(img_path) as im:
            width, height = im.size
        assert (width, height) == (1024, 1024), f'Unexpected image size {width}x{height}: {img_path}'

        instances = np.zeros((height, width), np.uint16)
        ignored = np.zeros((height, width), bool)
        reference_union = np.zeros_like(ignored)
        centers = []
        count = 0
        for ann in by_image[row['image_id']]:
            mask = raster(ann['segmentation'], height, width)
            if ann.get('iscrowd') or ann.get('ignore') or ann.get('ignore_flag'):
                ignored |= mask
                continue
            count += 1
            assert count < 65536
            instances[mask] = count
            reference_union |= mask
            if mask.any():
                ys, xs = np.where(mask)
                centers.append((float(xs.mean()), float(ys.mean())))
        assert np.array_equal(instances > 0, reference_union)

        cache_file = f'validation/{img_path.stem}.npz'
        target = out_dir / cache_file
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.npz.partial')
        with tmp.open('wb') as f:
            np.savez_compressed(
                f,
                instances=instances,
                valid=(~ignored).astype(np.uint8),
                centers=np.asarray(centers, dtype=np.float32).reshape(-1, 2),
            )
        os.replace(tmp, target)
        manifest['splits']['validation'].append({
            'image': row['image'],
            'image_id': row['image_id'],
            'group': row['source_tile_group'],
            'annotation': 'bonai_shanghai_xian_test.json',
            'image_sha256': sha256_file(img_path),
            'cache_file': cache_file,
            'cache_sha256': sha256_file(target),
            'roofs': count,
        })
        if idx % 100 == 0 or idx == len(records):
            print(f'[official_test_v1] {idx}/{len(records)} cached', flush=True)

    manifest['splits']['validation'].sort(key=lambda r: r['image'])
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[DONE] Built BONAI official_test_v1 cache: {out_dir} (300 images, 66 groups)', flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--bonai-ws', default='/home/sxzx409/roof_datasets_20261202/bonai_workspace')
    parser.add_argument('--out-dir', default=None)
    args = parser.parse_args()
    ws = Path(args.bonai_ws).resolve()
    out = Path(args.out_dir).resolve() if args.out_dir else (ws / 'prepared/official_test_v1')
    build_official_test_cache(ws, out)


if __name__ == '__main__':
    main()
