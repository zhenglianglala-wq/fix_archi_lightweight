"""统一屋顶纠错模型的解耦训练损失 v2。

改进点：
1. Logit 空间稳定 BCEWithLogitsLoss + SoftDice，彻底消除概率 clamp 导致的梯度截断；
2. 可选 3px 边缘加权（boundary_weight），专门提升偏移与局部缺损的屋顶边界精度；
3. 支持分阶段控制（joint / proposal_only / accept_only），配合接受头输入 detach 消除提议与筛选的梯度冲突；
4. 可选位移场平滑正则（flow_smooth_weight），避免 2D 位移对齐产生撕裂伪影。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def soft_dice_loss(prob: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = prob.float() * valid
    target = target.float() * valid
    inter = (prob * target).flatten(1).sum(1)
    union = (prob + target).flatten(1).sum(1)
    dice = (2.0 * inter + eps) / (union + eps)
    return (1.0 - dice).mean()


def focal_tversky_loss(
    prob: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    alpha: float = 0.35,
    beta: float = 0.65,
    gamma: float = 1.33,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Focal-Tversky 损失（beta > alpha 重点惩罚假阴性/整栋漏标，gamma > 1 聚焦难例）。"""
    p = prob.float() * valid
    t = target.float() * valid
    tp = (p * t).flatten(1).sum(1)
    fp = (p * (1.0 - t) * valid).flatten(1).sum(1)
    fn = ((1.0 - p) * t * valid).flatten(1).sum(1)
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return (1.0 - tversky).clamp_min(1e-6).pow(gamma).mean()


def extract_boundary_band(mask_binary: torch.Tensor, radius: int = 3) -> torch.Tensor:
    """提取距二值前景边界 radius 像素内的边缘带掩膜（纯张量形态学，无外部依赖）。"""
    k = 2 * radius + 1
    m = mask_binary.float()
    dilated = F.max_pool2d(m, kernel_size=k, stride=1, padding=radius)
    eroded = 1.0 - F.max_pool2d(1.0 - m, kernel_size=k, stride=1, padding=radius)
    return ((dilated - eroded) > 0.5).float()


def rgb_auxiliary_loss(
    rgb_roof_logits: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    use_focal_tversky: bool = False,
    tversky_alpha: float = 0.35,
    tversky_beta: float = 0.65,
    tversky_gamma: float = 1.33,
) -> torch.Tensor:
    """纯影像屋顶语义分支监督：BCEWithLogits + SoftDice / Focal-Tversky。"""
    mask = valid > 0.5
    if not mask.any():
        return rgb_roof_logits.sum() * 0.0
    target = (reference >= 0.5).float()
    bce = F.binary_cross_entropy_with_logits(rgb_roof_logits.float(), target, reduction='none')
    bce_mean = (bce * mask).sum() / mask.sum().clamp_min(1)
    prob = torch.sigmoid(rgb_roof_logits.float())
    if use_focal_tversky:
        region = focal_tversky_loss(prob, target, mask.float(), alpha=tversky_alpha, beta=tversky_beta, gamma=tversky_gamma)
    else:
        region = soft_dice_loss(prob, target, mask.float())
    return 0.5 * bce_mean + 0.5 * region


def flow_smoothness_loss(flow_px: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """2D 位移场一阶总变差平滑正则，防止局部撕裂。"""
    dy = (flow_px[:, :, 1:, :] - flow_px[:, :, :-1, :]).abs()
    dx = (flow_px[:, :, :, 1:] - flow_px[:, :, :, :-1]).abs()
    vy = (valid[:, :, 1:, :] > 0.5).float()
    vx = (valid[:, :, :, 1:] > 0.5).float()
    ly = (dy * vy).sum() / vy.sum().clamp_min(1.0)
    lx = (dx * vx).sum() / vx.sum().clamp_min(1.0)
    return 0.5 * (ly + lx)


def proposal_correction_loss(
    current: torch.Tensor,
    candidate: torch.Tensor,
    candidate_logit: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    error_focus_weight: float = 3.0,
    clean_preserve_weight: float = 0.5,
    boundary_weight: float = 1.0,
    use_focal_tversky: bool = False,
    tversky_alpha: float = 0.35,
    tversky_beta: float = 0.65,
    tversky_gamma: float = 1.33,
) -> dict[str, torch.Tensor]:
    """纠错提议损失：Logit 空间加权 BCE（错误区+边缘带） + 软 Dice/Focal-Tversky + 温和正确区保持正则。"""
    mask = (valid > 0.5).float()
    target = (reference >= 0.5).float()
    cur_hard = current >= 0.5
    ref_hard = reference >= 0.5
    is_wrong = (cur_hard != ref_hard).float()
    is_correct = 1.0 - is_wrong

    bce = F.binary_cross_entropy_with_logits(candidate_logit.float(), target, reduction='none')
    pixel_weight = 1.0 + (error_focus_weight - 1.0) * is_wrong
    if boundary_weight > 1.0:
        band = extract_boundary_band(target, radius=3)
        pixel_weight = pixel_weight + (boundary_weight - 1.0) * band
    pixel_weight = pixel_weight * mask
    weighted_bce = (bce * pixel_weight).sum() / pixel_weight.sum().clamp_min(1.0)

    if use_focal_tversky:
        region = focal_tversky_loss(candidate.float(), target, mask, alpha=tversky_alpha, beta=tversky_beta, gamma=tversky_gamma)
    else:
        region = soft_dice_loss(candidate.float(), target, mask)

    correct_mask = is_correct * mask
    preserve_penalty = ((candidate.float() - current.float()).abs() * correct_mask).sum() / correct_mask.sum().clamp_min(1.0)

    total = weighted_bce + 0.5 * region + clean_preserve_weight * preserve_penalty
    return {
        'proposal_total': total,
        'proposal_bce': weighted_bce.detach(),
        'proposal_dice': region.detach(),
        'preserve_penalty': preserve_penalty.detach(),
    }


def accept_targets(current: torch.Tensor, candidate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """生成三分类标签：0=修复(翻转后与参考一致), 1=损坏(翻转后与参考相反), 2=中性(二值标签未变)。"""
    flip = (current >= 0.5) != (candidate >= 0.5)
    correct = (candidate >= 0.5) == (reference >= 0.5)
    return torch.where(flip, torch.where(correct, 0, 1), 2).squeeze(1).long()


def accept_head_loss(
    steps: list[dict[str, torch.Tensor]],
    reference: torch.Tensor,
    valid: torch.Tensor,
    min_delta: float = 1e-3,
) -> torch.Tensor:
    """在提议存在实质修改 (|delta| >= min_delta) 的有效像素上按补/删等权监督多尺度接受头。"""
    valid_mask = valid[:, 0] > 0.5
    total_loss = reference.new_zeros((), dtype=torch.float32)
    active_terms = 0

    for step in steps:
        logits = step['accept_logits'].float()
        before = step['before']
        proposed = step['proposed_candidate']
        target = accept_targets(before, proposed, reference)
        ce = F.cross_entropy(logits, target, reduction='none')
        delta = (proposed - before)[:, 0]

        for action_mask in (delta >= min_delta, delta <= -min_delta):
            sel = action_mask & valid_mask
            if sel.any():
                total_loss = total_loss + (ce * sel).sum() / sel.sum().clamp_min(1)
                active_terms += 1

    if active_terms == 0:
        return steps[0]['accept_logits'].sum() * 0.0
    return total_loss / active_terms


class UnifiedCorrectionLoss(nn.Module):
    """联合/分阶段训练损失：支持 joint / proposal_only / accept_only 三种模式。"""

    def __init__(
        self,
        rgb_aux_weight: float = 0.5,
        proposal_weight: float = 1.0,
        accept_weight: float = 0.5,
        error_focus_weight: float = 3.0,
        clean_preserve_weight: float = 0.5,
        boundary_weight: float = 1.0,
        flow_smooth_weight: float = 0.02,
        use_focal_tversky: bool = False,
        tversky_alpha: float = 0.35,
        tversky_beta: float = 0.65,
        tversky_gamma: float = 1.33,
    ):
        super().__init__()
        self.rgb_aux_weight = rgb_aux_weight
        self.proposal_weight = proposal_weight
        self.accept_weight = accept_weight
        self.error_focus_weight = error_focus_weight
        self.clean_preserve_weight = clean_preserve_weight
        self.boundary_weight = boundary_weight
        self.flow_smooth_weight = flow_smooth_weight
        self.use_focal_tversky = bool(use_focal_tversky)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_gamma = float(tversky_gamma)

    def forward(
        self,
        rollout_result: dict,
        reference: torch.Tensor,
        valid: torch.Tensor,
        stage: str = 'joint',
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        steps = rollout_result['steps']
        rgb_logits = rollout_result['rgb_roof_logits']

        if stage == 'accept_only':
            loss_accept = accept_head_loss(steps, reference, valid)
            zero = loss_accept.new_zeros(())
            return loss_accept, {
                'total_loss': loss_accept.detach(),
                'rgb_aux_loss': zero,
                'proposal_loss': zero,
                'accept_loss': loss_accept.detach(),
            }

        loss_rgb = rgb_auxiliary_loss(
            rgb_logits, reference, valid,
            use_focal_tversky=self.use_focal_tversky,
            tversky_alpha=self.tversky_alpha,
            tversky_beta=self.tversky_beta,
            tversky_gamma=self.tversky_gamma,
        )

        prop_loss_sum = rgb_logits.new_zeros((), dtype=torch.float32)
        flow_loss_sum = rgb_logits.new_zeros((), dtype=torch.float32)
        flow_terms = 0
        for step in steps:
            prop_stats = proposal_correction_loss(
                current=step['before'],
                candidate=step['proposed_candidate'],
                candidate_logit=step['candidate_logit'],
                reference=reference,
                valid=valid,
                error_focus_weight=self.error_focus_weight,
                clean_preserve_weight=self.clean_preserve_weight,
                boundary_weight=self.boundary_weight,
                use_focal_tversky=self.use_focal_tversky,
                tversky_alpha=self.tversky_alpha,
                tversky_beta=self.tversky_beta,
                tversky_gamma=self.tversky_gamma,
            )
            prop_loss_sum = prop_loss_sum + prop_stats['proposal_total']
            if 'flow_px' in step:
                flow_loss_sum = flow_loss_sum + flow_smoothness_loss(step['flow_px'], valid)
                flow_terms += 1
        loss_prop = prop_loss_sum / len(steps)
        if flow_terms > 0 and self.flow_smooth_weight > 0:
            loss_prop = loss_prop + self.flow_smooth_weight * (flow_loss_sum / flow_terms)

        if stage == 'proposal_only':
            total = self.rgb_aux_weight * loss_rgb + self.proposal_weight * loss_prop
            loss_accept = total.new_zeros(())
        else:
            loss_accept = accept_head_loss(steps, reference, valid)
            total = (
                self.rgb_aux_weight * loss_rgb
                + self.proposal_weight * loss_prop
                + self.accept_weight * loss_accept
            )

        metrics = {
            'total_loss': total.detach(),
            'rgb_aux_loss': loss_rgb.detach(),
            'proposal_loss': loss_prop.detach(),
            'accept_loss': loss_accept.detach(),
        }
        return total, metrics
