"""统一屋顶纠错模型无参考闭环推理接口 v2。"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F


DEFAULT_ACCEPT_RULE = {
    'add_minimum': 0.55,
    'erase_minimum': 0.55,
    'margin': 0.05,
}


def validate_accept_rule(rule: dict[str, float]) -> None:
    if set(rule) != {'add_minimum', 'erase_minimum', 'margin'}:
        raise ValueError('接受规则必须包含 add_minimum, erase_minimum, margin')
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in rule.values()):
        raise ValueError('接受规则阈值必须为 [0, 1] 内的有限数')


def accept_permission(
    current: torch.Tensor,
    candidate: torch.Tensor,
    accept_logits: torch.Tensor,
    rule: dict[str, float],
    min_delta: float = 1e-3,
) -> torch.Tensor:
    """根据三尺度接受头输出的三分类 logits 判断是否允许执行候选修改。"""
    validate_accept_rule(rule)
    if accept_logits.shape != (len(current), 3, *current.shape[-2:]):
        raise ValueError('接受头须输出 [B, 3, H, W] 分数图')
    prob = accept_logits.detach().float().softmax(dim=1)
    threshold = torch.where(candidate > current, rule['add_minimum'], rule['erase_minimum'])
    changed = (candidate - current).abs() >= min_delta
    return (
        torch.isfinite(accept_logits).all(dim=1, keepdim=True)
        & changed
        & (prob[:, :1] >= threshold)
        & ((prob[:, :1] - prob[:, 1:2]) >= rule['margin'])
    )


def pad_to_multiple(tensor: torch.Tensor, multiple: int = 32) -> tuple[torch.Tensor, tuple[int, int]]:
    _, _, h, w = tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (0, 0)
    padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode='reflect')
    return padded, (pad_h, pad_w)


def unpad_tensor(tensor: torch.Tensor, pad_hw: tuple[int, int]) -> torch.Tensor:
    pad_h, pad_w = pad_hw
    if pad_h == 0 and pad_w == 0:
        return tensor
    h, w = tensor.shape[-2:]
    return tensor[..., : h - pad_h, : w - pad_w]


def run_episode(
    model,
    rgb: torch.Tensor,
    initial_probability: torch.Tensor,
    rounds: int = 2,
    use_accept_gate: bool = True,
    accept_rule: dict[str, float] | None = None,
    early_stop_tol: float = 1e-3,
    detach_between_rounds: bool = True,
) -> dict:
    """执行多轮无参考屋顶标注纠错。"""
    if rounds < 1:
        raise ValueError('rounds 必须 >= 1')
    rule = DEFAULT_ACCEPT_RULE if accept_rule is None else accept_rule

    orig_h, orig_w = rgb.shape[-2:]
    rgb_pad, pad_hw = pad_to_multiple(rgb, 32)
    cur_pad, _ = pad_to_multiple(initial_probability, 32)
    last_change = torch.zeros_like(cur_pad)

    img_feats, rgb_roof_logits = model.encode_rgb(rgb_pad)

    states = [initial_probability]
    steps = []
    rounds_executed = 0

    for idx in range(rounds):
        rounds_executed += 1
        out = model.step_with_cached_rgb(img_feats, rgb_roof_logits, cur_pad, last_change)
        candidate_pad = out['candidate']

        if use_accept_gate:
            allowed = accept_permission(cur_pad, candidate_pad, out['accept_logits'], rule)
            after_pad = torch.where(allowed, candidate_pad, cur_pad)
        else:
            allowed = torch.ones_like(cur_pad, dtype=torch.bool)
            after_pad = candidate_pad

        actual_change = after_pad - cur_pad
        step_rec = {
            'index': idx,
            'before': unpad_tensor(cur_pad, pad_hw),
            'proposed_candidate': unpad_tensor(candidate_pad, pad_hw),
            'candidate_logit': unpad_tensor(out['candidate_logit'], pad_hw),
            'raw_delta': unpad_tensor(out['delta'], pad_hw),
            'gate': unpad_tensor(out['gate'], pad_hw),
            'accept_logits': unpad_tensor(out['accept_logits'], pad_hw),
            'gate_permitted': unpad_tensor(allowed, pad_hw),
            'after': unpad_tensor(after_pad, pad_hw),
        }
        if 'flow_px' in out:
            step_rec['flow_px'] = unpad_tensor(out['flow_px'], pad_hw)
        steps.append(step_rec)

        next_cur = after_pad.detach() if detach_between_rounds else after_pad
        next_hist = actual_change.detach() if detach_between_rounds else actual_change
        states.append(unpad_tensor(next_cur, pad_hw))

        max_delta = float(actual_change.abs().max().item())
        cur_pad, last_change = next_cur, next_hist

        if not model.training and early_stop_tol > 0 and max_delta < early_stop_tol:
            break

    final_prob = states[-1]
    assert final_prob.shape[-2:] == (orig_h, orig_w)
    return {
        'probability': final_prob,
        'mask': (final_prob >= 0.5).to(final_prob.dtype),
        'rgb_roof_logits': unpad_tensor(rgb_roof_logits, pad_hw),
        'states': states,
        'steps': steps,
        'rounds_executed': rounds_executed,
    }
