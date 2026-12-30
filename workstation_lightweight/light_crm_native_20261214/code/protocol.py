"""Frozen project scoring and mild85 corruption, copied from the audited run."""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
def boundary_counts(target, prediction, valid=None, tolerance=2):
    if tolerance < 0:
        raise ValueError("Boundary tolerance cannot be negative")
    valid = np.ones_like(target, dtype=bool) if valid is None else valid
    # Remove the uncertain band's neighborhood so ignored roofs cannot create
    # either artificial boundary matches or artificial boundary errors.
    safe = ~binary_dilation(~valid, iterations=tolerance + 1) if (~valid).any() else valid
    target_edge = (target & ~binary_erosion(target, border_value=0)) & safe
    prediction_edge = (prediction & ~binary_erosion(prediction, border_value=0)) & safe
    target_near = binary_dilation(target_edge, iterations=tolerance) if tolerance else target_edge
    prediction_near = binary_dilation(prediction_edge, iterations=tolerance) if tolerance else prediction_edge
    return {"target_edges": int(target_edge.sum()), "prediction_edges": int(prediction_edge.sum()),
            "matched_target_edges": int((target_edge & prediction_near).sum()),
            "matched_prediction_edges": int((prediction_edge & target_near).sum())}


def boundary_score(counts):
    precision = counts["matched_prediction_edges"] / counts["prediction_edges"] if counts["prediction_edges"] else 0.
    recall = counts["matched_target_edges"] / counts["target_edges"] if counts["target_edges"] else 0.
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.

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
    """固定历史 mild85 退化，实际三库审核输入约 75.60%。"""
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

