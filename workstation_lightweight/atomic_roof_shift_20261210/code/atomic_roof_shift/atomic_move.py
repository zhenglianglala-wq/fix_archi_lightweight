"""Commit a translation as one operation, with an explicit no-move candidate."""

import numpy as np
from scipy import ndimage
import torch


def translate_components(initial, flow, gate, evidence, *, min_gate=0.50, min_gain=0.08):
    """Move whole components using native integer offsets and RGB evidence."""
    labels, _ = ndimage.label(initial)
    occupied = initial.copy()
    proposals = []
    height, width = initial.shape
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        component = labels[box] == index
        y, x = np.nonzero(component)
        if y.size < 16:
            continue
        y, x = y + box[0].start, x + box[1].start
        confidence = float(gate[y, x].mean())
        if not np.isfinite(confidence) or confidence < min_gate:
            continue
        dx, dy = np.median(flow[:, y, x], axis=1)
        if not np.isfinite((dx, dy)).all():
            continue
        dx, dy = int(np.rint(dx)), int(np.rint(dy))
        if dx * dx + dy * dy < 4:
            continue
        new_y, new_x = y + dy, x + dx
        if (
            new_y.min() < 0 or new_x.min() < 0 or new_y.max() >= height or new_x.max() >= width
            or ((labels[new_y, new_x] != 0) & (labels[new_y, new_x] != index)).any()
        ):
            continue
        # Shape and pixel count are unchanged. Compare evidence on pixels that actually change.
        enters = labels[new_y, new_x] != index
        reverse_y, reverse_x = y - dy, x - dx
        inside = (reverse_y >= 0) & (reverse_y < height) & (reverse_x >= 0) & (reverse_x < width)
        exits = np.ones(y.size, dtype=bool)
        exits[inside] = labels[reverse_y[inside], reverse_x[inside]] != index
        gain = float(evidence[new_y[enters], new_x[enters]].mean() - evidence[y[exits], x[exits]].mean())
        if np.isfinite(gain) and gain >= min_gain:
            proposals.append((gain, index, y, x, new_y, new_x))

    claimed = np.zeros_like(initial)
    for _, _, y, x, new_y, new_x in sorted(proposals, key=lambda entry: (-entry[0], entry[1])):
        if not claimed[new_y, new_x].any():
            occupied[y, x] = False
            occupied[new_y, new_x] = True
            claimed[new_y, new_x] = True
    return occupied


def move_batch(prior, flow, gate, evidence, original_hw):
    height, width = original_hw
    with torch.no_grad():
        data = [
            value[..., :height, :width].detach().float().cpu().numpy()
            for value in (prior, flow, gate, evidence)
        ]
        shifted = [
            translate_components(mask[0] >= 0.5, field, vote[0], rgb[0])
            for mask, field, vote, rgb in zip(*data)
        ]
        result = prior.clone()
        result[..., :height, :width] = torch.from_numpy(np.stack(shifted)[:, None]).to(prior.device)
    return result
