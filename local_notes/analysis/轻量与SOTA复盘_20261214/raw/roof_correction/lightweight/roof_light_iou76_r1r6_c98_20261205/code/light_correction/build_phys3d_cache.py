"""只读解析 BONAI 公开 roof_coco 标注中的 3D roof_to_footprint_offset 与 footprint_mask，生成紧凑 s4 物理监督缓存。

严格不修改原始 BONAI 数据与 native_full_v1 缓存；仅输出独立只读 npz 供 Branch D 物理辅助监督使用。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _poly_to_mask(seg, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if not seg:
        return mask
    if isinstance(seg, list):
        for poly in seg:
            if isinstance(poly, list) and len(poly) >= 6:
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                pts = np.round(pts).astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
    return mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--bonai-root', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--stride', type=int, default=4)
    args = parser.parse_args()

    broot = Path(args.bonai_root)
    ann_dir = broot / 'annotations' / 'roof_coco'
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stride = int(args.stride)

    index: dict[str, str] = {}
    jsons = sorted([p for p in ann_dir.glob('*_trainval.json') if not p.name.startswith('._')])
    if not jsons:
        raise FileNotFoundError(f'未在 {ann_dir} 找到 *_trainval.json')

    total_imgs = 0
    for jp in jsons:
        data = json.loads(jp.read_text(encoding='utf-8'))
        img_by_id = {int(im['id']): im for im in data.get('images', [])}
        anns_by_img: dict[int, list] = {}
        for ann in data.get('annotations', []):
            if ann.get('ignore_flag', 0):
                continue
            anns_by_img.setdefault(int(ann['image_id']), []).append(ann)

        for img_id, im in img_by_id.items():
            fname = Path(im['file_name']).name
            h, w = int(im.get('height', 1024)), int(im.get('width', 1024))
            sh, sw = h // stride, w // stride
            off_map = np.zeros((2, sh, sw), dtype=np.float16)
            roof_all = np.zeros((h, w), dtype=np.uint8)
            foot_all = np.zeros((h, w), dtype=np.uint8)

            for ann in anns_by_img.get(img_id, []):
                rm = _poly_to_mask(ann.get('segmentation'), h, w)
                fm = _poly_to_mask(ann.get('footprint_mask'), h, w)
                roof_all |= rm
                foot_all |= fm
                off = ann.get('roof_to_footprint_offset')
                if off is None and ann.get('offset') is not None:
                    o = ann['offset']
                    off = [-float(o[0]), -float(o[1])]
                if off is not None and len(off) == 2 and rm.any():
                    rm_s = cv2.resize(rm, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
                    dx = float(np.clip(off[0], -64.0, 64.0))
                    dy = float(np.clip(off[1], -64.0, 64.0))
                    off_map[0, rm_s] = dx
                    off_map[1, rm_s] = dy

            # 纯侧立面/地基负区 = footprint 中不属于 roof 的像素
            facade = ((foot_all > 0) & (roof_all == 0)).astype(np.uint8)
            facade_s = (cv2.resize(facade, (sw, sh), interpolation=cv2.INTER_AREA) >= 0.25).astype(np.uint8)
            roof_s = (cv2.resize(roof_all, (sw, sh), interpolation=cv2.INTER_AREA) >= 0.25).astype(np.uint8)

            out_name = f'{Path(fname).stem}.npz'
            np.savez_compressed(out_dir / out_name, offset_s4=off_map, facade_s4=facade_s, roof_s4=roof_s)
            index[fname] = out_name
            total_imgs += 1

    (out_dir / 'phys3d_index.json').write_text(
        json.dumps({'stride': stride, 'count': total_imgs, 'files': index}, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'Built BONAI phys3d cache: {total_imgs} images -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
