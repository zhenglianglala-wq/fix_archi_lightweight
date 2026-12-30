"""GL-LightMamba 解耦训练损失（严格对齐 w2_e2 基础配方 + O1/O2-FG 轻量同源辅助监督）。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def soft_dice_loss(prob: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = prob.float() * valid
    target = target.float() * valid
    inter = (prob * target).flatten(1).sum(1)
    union = (prob + target).flatten(1).sum(1)
    return (1.0 - (2.0 * inter + eps) / (union + eps)).mean()


def focal_tversky_loss(
    prob: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    alpha: float = 0.35,
    beta: float = 0.65,
    gamma: float = 1.33,
    eps: float = 1e-6,
) -> torch.Tensor:
    p = prob.float() * valid
    t = target.float() * valid
    tp = (p * t).flatten(1).sum(1)
    fp = (p * (1.0 - t) * valid).flatten(1).sum(1)
    fn = ((1.0 - p) * t * valid).flatten(1).sum(1)
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return (1.0 - tversky).clamp_min(1e-6).pow(gamma).mean()


def rgb_auxiliary_loss(
    rgb_roof_logits: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    use_focal_tversky: bool = True,
    tversky_alpha: float = 0.35,
    tversky_beta: float = 0.65,
    tversky_gamma: float = 1.33,
) -> torch.Tensor:
    mask = valid > 0.5
    if not mask.any():
        return rgb_roof_logits.sum() * 0.0
    target = (reference >= 0.5).float()
    bce = F.binary_cross_entropy_with_logits(rgb_roof_logits.float(), target, reduction='none')
    bce_mean = (bce * mask).sum() / mask.sum().clamp_min(1)
    prob = torch.sigmoid(rgb_roof_logits.float())
    region = (
        focal_tversky_loss(prob, target, mask.float(), tversky_alpha, tversky_beta, tversky_gamma)
        if use_focal_tversky
        else soft_dice_loss(prob, target, mask.float())
    )
    return 0.5 * bce_mean + 0.5 * region


def proposal_correction_loss(
    current: torch.Tensor,
    candidate: torch.Tensor,
    candidate_logit: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    error_focus_weight: float = 3.0,
    clean_preserve_weight: float = 0.5,
    use_focal_tversky: bool = True,
    tversky_alpha: float = 0.35,
    tversky_beta: float = 0.65,
    tversky_gamma: float = 1.33,
) -> torch.Tensor:
    mask = (valid > 0.5).float()
    target = (reference >= 0.5).float()
    cur_hard = current >= 0.5
    ref_hard = reference >= 0.5
    is_wrong = (cur_hard != ref_hard).float()
    is_correct = 1.0 - is_wrong

    bce = F.binary_cross_entropy_with_logits(candidate_logit.float(), target, reduction='none')
    pixel_weight = (1.0 + (error_focus_weight - 1.0) * is_wrong) * mask
    weighted_bce = (bce * pixel_weight).sum() / pixel_weight.sum().clamp_min(1.0)

    region = (
        focal_tversky_loss(candidate.float(), target, mask, tversky_alpha, tversky_beta, tversky_gamma)
        if use_focal_tversky
        else soft_dice_loss(candidate.float(), target, mask)
    )

    correct_mask = is_correct * mask
    preserve_penalty = ((candidate.float() - current.float()).abs() * correct_mask).sum() / correct_mask.sum().clamp_min(1.0)
    return weighted_bce + 0.5 * region + clean_preserve_weight * preserve_penalty


def birth_blank_auxiliary_loss(
    birth_logit: torch.Tensor,
    current: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    tversky_alpha: float = 0.35,
    tversky_beta: float = 0.65,
    tversky_gamma: float = 1.33,
    safe_v2: bool = False,
) -> torch.Tensor:
    """O1 空白区新建辅助监督。

    safe_v2=True（O1-v2 修复版）：
    - 全空白有效区采用 Focal-BCE (gamma=2.0)，消灭干净图上 3x+2:1 偏置导致的假阳性梯度爆炸；
    - 仅对本批中真实存在漏标正样本 (>=64 px) 的图计算温和 Soft-Dice，干净图与次轮不触发退化区域惩罚。
    """
    blank_valid = ((current < 0.5) & (valid > 0.5)).float()
    if blank_valid.sum() < 1.0:
        return birth_logit.sum() * 0.0
    target = (reference >= 0.5).float()
    bce = F.binary_cross_entropy_with_logits(birth_logit.float(), target, reduction='none')
    prob = torch.sigmoid(birth_logit.float())
    if safe_v2:
        pt = torch.where(target > 0.5, prob, 1.0 - prob).clamp(1e-5, 1.0)
        focal_bce = ((1.0 - pt) ** 2.0) * bce
        bce_mean = (focal_bce * blank_valid).sum() / blank_valid.sum().clamp_min(1.0)
        # 仅在确实含漏标正样本的图上叠加 Soft-Dice，避免 clean 图 tp=fn=0 时区域损失退化为 1.0
        pos_counts = (target * blank_valid).flatten(1).sum(1)
        has_miss = pos_counts >= 64.0
        if has_miss.any():
            p_m = (prob * blank_valid)[has_miss]
            t_m = (target * blank_valid)[has_miss]
            inter = (p_m * t_m).flatten(1).sum(1)
            union = (p_m + t_m).flatten(1).sum(1)
            dice = (1.0 - (2.0 * inter + 1e-6) / (union + 1e-6)).mean()
            return bce_mean + 0.35 * dice
        return bce_mean

    # 兼容旧版 v1
    pos_weight = 1.0 + 2.0 * target
    bce_mean = (bce * pos_weight * blank_valid).sum() / (pos_weight * blank_valid).sum().clamp_min(1.0)
    region = focal_tversky_loss(prob, target, blank_valid, tversky_alpha, tversky_beta, tversky_gamma)
    return 0.5 * bce_mean + 0.5 * region


def warp_regularization_loss(
    warp_flow: torch.Tensor,
    warp_gate: torch.Tensor,
    current: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """ShiftWarp 极轻空间平滑 + 干净样本门控归零正则（鼓励整栋屋顶平滑刚性平移、未改坏区不动）。"""
    flow = warp_flow.float()
    tv_x = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
    tv_y = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean()
    smooth = (tv_x + tv_y) / 16.0  # 归一化到 [0, 2] 量级

    # 识别本批中的无误样本（全图有效像素几乎完全一致），压制其 warp_gate 归零
    err_cnt = (((current >= 0.5) != (reference >= 0.5)) & (valid > 0.5)).flatten(1).sum(1)
    is_clean = (err_cnt < 4).float().view(-1, 1, 1, 1)
    clean_gate_pen = (warp_gate.float() * is_clean).sum() / (is_clean.sum() * warp_gate[0].numel()).clamp_min(1.0)
    return smooth + clean_gate_pen


def center_field_loss(
    center_pred: torch.Tensor,
    center_target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """O2-FG 单栋实例屋顶内距离中心峰回归损失（仅公开实例多边形生成真值，零额外标注）。"""
    mask = (valid > 0.5).float()
    if mask.sum() < 1.0:
        return center_pred.sum() * 0.0
    # 屋顶前景内部加权 3x，突出每个实例中心峰
    w = (1.0 + 2.0 * (center_target > 0.05).float()) * mask
    loss = F.smooth_l1_loss(center_pred.float(), center_target.float(), beta=0.1, reduction='none')
    return (loss * w).sum() / w.sum().clamp_min(1.0)


def accept_targets(current: torch.Tensor, candidate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    flip = (current >= 0.5) != (candidate >= 0.5)
    correct = (candidate >= 0.5) == (reference >= 0.5)
    return torch.where(flip, torch.where(correct, 0, 1), 2).squeeze(1).long()


def accept_head_loss(
    steps: list[dict[str, torch.Tensor]],
    reference: torch.Tensor,
    valid: torch.Tensor,
    min_delta: float = 1e-3,
    o4_balanced: bool = False,
) -> torch.Tensor:
    valid_mask = valid[:, 0] > 0.5
    total_loss = reference.new_zeros((), dtype=torch.float32)
    active_terms = 0
    cls_weight = (
        torch.tensor([1.0, 1.15, 0.5], device=reference.device, dtype=torch.float32)
        if o4_balanced
        else None
    )
    for step in steps:
        logits = step['accept_logits'].float()
        before = step['before']
        proposed = step['proposed_candidate']
        target = accept_targets(before, proposed, reference)
        ce = F.cross_entropy(logits, target, weight=cls_weight, reduction='none')
        delta = (proposed - before)[:, 0]
        for action_mask in (delta >= min_delta, delta <= -min_delta):
            sel = action_mask & valid_mask
            if sel.any():
                total_loss = total_loss + (ce * sel).sum() / sel.sum().clamp_min(1)
                active_terms += 1
    if active_terms == 0:
        return steps[0]['accept_logits'].sum() * 0.0
    return total_loss / active_terms


class GLLightCorrectionLoss(nn.Module):
    def __init__(
        self,
        rgb_aux_weight: float = 1.0,
        proposal_weight: float = 1.0,
        accept_weight: float = 0.5,
        birth_aux_weight: float = 0.25,
        birth_safe_v2: bool = False,
        warp_reg_weight: float = 0.03,
        o4_balanced_accept: bool = False,
        center_aux_weight: float = 0.30,
        error_focus_weight: float = 3.0,
        clean_preserve_weight: float = 0.5,
        use_focal_tversky: bool = True,
        tversky_alpha: float = 0.35,
        tversky_beta: float = 0.65,
        tversky_gamma: float = 1.33,
    ):
        super().__init__()
        self.rgb_aux_weight = float(rgb_aux_weight)
        self.proposal_weight = float(proposal_weight)
        self.accept_weight = float(accept_weight)
        self.birth_aux_weight = float(birth_aux_weight)
        self.birth_safe_v2 = bool(birth_safe_v2)
        self.warp_reg_weight = float(warp_reg_weight)
        self.o4_balanced_accept = bool(o4_balanced_accept)
        self.center_aux_weight = float(center_aux_weight)
        self.error_focus_weight = float(error_focus_weight)
        self.clean_preserve_weight = float(clean_preserve_weight)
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
        center_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        steps = rollout_result['steps']
        rgb_logits = rollout_result['rgb_roof_logits']

        if stage == 'accept_only':
            loss_accept = accept_head_loss(steps, reference, valid, o4_balanced=self.o4_balanced_accept)
            zero = loss_accept.new_zeros(())
            return loss_accept, {
                'total_loss': loss_accept.detach(),
                'rgb_aux_loss': zero,
                'proposal_loss': zero,
                'birth_aux_loss': zero,
                'warp_reg_loss': zero,
                'center_loss': zero,
                'accept_loss': loss_accept.detach(),
            }

        loss_rgb = rgb_auxiliary_loss(
            rgb_logits, reference, valid,
            use_focal_tversky=self.use_focal_tversky,
            tversky_alpha=self.tversky_alpha,
            tversky_beta=self.tversky_beta,
            tversky_gamma=self.tversky_gamma,
        )

        prop_sum = rgb_logits.new_zeros((), dtype=torch.float32)
        birth_sum = rgb_logits.new_zeros((), dtype=torch.float32)
        warp_sum = rgb_logits.new_zeros((), dtype=torch.float32)
        birth_terms = 0
        warp_terms = 0
        for step in steps:
            prop_sum = prop_sum + proposal_correction_loss(
                current=step['before'],
                candidate=step['proposed_candidate'],
                candidate_logit=step['candidate_logit'],
                reference=reference,
                valid=valid,
                error_focus_weight=self.error_focus_weight,
                clean_preserve_weight=self.clean_preserve_weight,
                use_focal_tversky=self.use_focal_tversky,
                tversky_alpha=self.tversky_alpha,
                tversky_beta=self.tversky_beta,
                tversky_gamma=self.tversky_gamma,
            )
            if 'birth_logit' in step:
                birth_sum = birth_sum + birth_blank_auxiliary_loss(
                    birth_logit=step['birth_logit'],
                    current=step['before'],
                    reference=reference,
                    valid=valid,
                    tversky_alpha=self.tversky_alpha,
                    tversky_beta=self.tversky_beta,
                    tversky_gamma=self.tversky_gamma,
                    safe_v2=self.birth_safe_v2,
                )
                birth_terms += 1
            if 'warp_flow' in step:
                warp_sum = warp_sum + warp_regularization_loss(
                    warp_flow=step['warp_flow'],
                    warp_gate=step['warp_gate'],
                    current=step['before'],
                    reference=reference,
                    valid=valid,
                )
                warp_terms += 1

        loss_prop = prop_sum / len(steps)
        loss_birth = (birth_sum / birth_terms) if birth_terms > 0 else rgb_logits.new_zeros(())
        loss_warp = (warp_sum / warp_terms) if warp_terms > 0 else rgb_logits.new_zeros(())

        if 'center_pred' in rollout_result and center_target is not None:
            loss_center = center_field_loss(rollout_result['center_pred'], center_target, valid)
        else:
            loss_center = rgb_logits.new_zeros(())

        loss_accept = (
            accept_head_loss(steps, reference, valid, o4_balanced=self.o4_balanced_accept)
            if stage == 'joint'
            else rgb_logits.new_zeros(())
        )

        total = (
            self.rgb_aux_weight * loss_rgb
            + self.proposal_weight * loss_prop
            + (self.birth_aux_weight * loss_birth if birth_terms > 0 else 0.0)
            + (self.warp_reg_weight * loss_warp if warp_terms > 0 else 0.0)
            + (self.center_aux_weight * loss_center if ('center_pred' in rollout_result and center_target is not None) else 0.0)
            + (self.accept_weight * loss_accept if stage == 'joint' else 0.0)
        )
        return total, {
            'total_loss': total.detach(),
            'rgb_aux_loss': loss_rgb.detach(),
            'proposal_loss': loss_prop.detach(),
            'birth_aux_loss': loss_birth.detach(),
            'warp_reg_loss': loss_warp.detach(),
            'center_loss': loss_center.detach(),
            'accept_loss': loss_accept.detach(),
        }
