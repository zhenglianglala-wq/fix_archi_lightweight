"""Preserve the fixed audit inputs and replace the legacy Inria training tiles."""

import argparse
import json
from pathlib import Path
import re

from PIL import Image


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image_id(row):
    return Path(row["image"]).stem


def require_native(items, side, split):
    if not items:
        raise ValueError(f"{split} is empty")
    for entry in items:
        for field in ("image", "mask"):
            with Image.open(entry[field]) as image:
                if image.size != (side, side):
                    raise ValueError(f"{split}: {entry[field]} is {image.size}, expected {side}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("legacy", type=Path)
    parser.add_argument("native_inria", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    legacy = read_json(args.legacy)
    source = read_json(args.native_inria)
    native_dir = args.native_inria.parent
    manifest = {key: legacy[key] for key in ("whu_train", "whu_val", "inria_val")}

    for row in source["train"]:
        tile = row["tile"]
        number = int(re.search(r"\d+$", tile).group())
        key = "inria_calib" if number in (6, 7) else "inria_train"
        manifest.setdefault(key, []).append({
            **row,
            "image": str(native_dir / row["image"]),
            "mask": str(native_dir / row["mask"]),
            "dataset": "inria",
        })
    inria_tiles = {
        "train": {row["tile"] for row in manifest["inria_train"]},
        "calib": {row["tile"] for row in manifest["inria_calib"]},
        "audit": {image_id(row).split("_")[0] for row in manifest["inria_val"]},
    }
    if sum(map(len, inria_tiles.values())) != len(set.union(*inria_tiles.values())):
        raise ValueError("An Inria parent image appears in multiple splits")

    # Keep the existing audit list and draw calibration IDs from its disjoint official-val complement.
    audit_id = {image_id(row) for row in manifest["whu_val"]}
    first = manifest["whu_val"][0]
    images = Path(first["image"]).parent
    masks = Path(first["mask"]).parent
    calib = []
    for image in sorted(images.glob("val_*.png"), reverse=True):
        if image.stem in audit_id:
            continue
        mask = masks / image.name
        with Image.open(mask) as raw:
            if raw.convert("L").getbbox() is None:
                continue
        calib.append({"image": str(image), "mask": str(mask), "dataset": "whu"})
        if len(calib) == 120:
            break
    if len(calib) != 120:
        raise ValueError("Insufficient disjoint WHU calibration tiles")
    manifest["whu_calib"] = calib
    for key, items in manifest.items():
        require_native(items, 512 if key.startswith("whu_") else 1024, key)
    manifest["sources"] = {"legacy": str(args.legacy), "native_inria": str(args.native_inria)}
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: len(value) for key, value in manifest.items() if isinstance(value, list)}))


if __name__ == "__main__":
    main()
