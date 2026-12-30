"""OverLoCK-T + DINOv3 高精度屋顶纠错损失函数（支持 O1 无防御漏标监督、O2 中心峰与 O4 三动作接受头）。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from unified_correction.losses import (
    accept_targets,
    focal_tversky_loss,
    proposal_correction_loss,
    rgb_auxiliary_loss,
)


def birth_discovery_loss(
    birth_logits: torch.Tensor,
    current: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    tversky_alpha: float = 0.30,
    tversky_beta: float = 0.70,
    tversky_gamma: float = 1.33,
) -> torch.Tensor:
    """O1 空白区新建通路辅助损失：仅在输入标注为空 (current < 0.5) 的有效区计算，不附加保持惩罚，全力释放漏标召回。"""
    blank_valid = ((current < 0.5) & (valid > 0.5)).float()
    if not (blank_valid > 0.5).any():
        return birth_logits.sum() * 0.0
    target = (reference >= 0.5).float()
    bce = F.binary_cross_entropy_with_logits(birth_logits.float(), target, reduction='none')
    # 空白区漏标像素通常占比小，给正漏标像素适度聚焦权重 (3.0)
    w = (1.0 + 2.0 * target) * blank_valid
    bce_mean = (bce * w).sum() / w.sum().clamp_min(1.0)
    prob = torch.sigmoid(birth_logits.float())
    ft = focal_tversky_loss(
        prob,
        target,
        blank_valid,
        alpha=tversky_alpha,
        beta=tversky_beta,
        gamma=tversky_gamma,
    )
    return 0.5 * bce_mean + 0.5 * ft


def instance_center_loss(
    center_logits: torch.Tensor,
    center_target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """O2 逐实例屋顶内距离/中心峰损失：Smooth L1 + 屋顶芯峰值加权。"""
    mask = (valid > 0.5).float()
    if not (mask > 0.5).any():
        return center_logits.sum() * 0.0
    pred = torch.sigmoid(center_logits.float())
    tgt = center_target.float().clamp(0.0, 1.0)
    # 屋顶内部与中心峰区提高权重，防止大片背景 0 稀释回归梯度
    weight = (1.0 + 4.0 * tgt) * mask
    l1 = F.smooth_l1_loss(pred, tgt, beta=0.1, reduction='none')
    return (l1 * weight).sum() / weight.sum().clamp_min(1.0)


def decoupled_accept_loss(
    steps: list[dict[str, torch.Tensor]],
    reference: torch.Tensor,
    valid: torch.Tensor,
    decouple_birth_action: bool = False,
    birth_dist_threshold: float = 0.25,
    min_delta: float = 1e-3,
) -> torch.Tensor:
    """在实质修改像素上按动作等权监督接受头（支持 2 动作 add/erase 或 O4 3 动作 add_refine/add_birth/erase）。"""
    valid_mask = valid[:, 0] > 0.5
    total = reference.new_zeros((), dtype=torch.float32)
    terms = 0

    for step in steps:
        logits = step['accept_logits'].float()
        before = step['before']
        proposed = step['proposed_candidate']
        target = accept_targets(before, proposed, reference)
        ce = F.cross_entropy(logits, target, reduction='none')
        delta = (proposed - before)[:, 0]

        if decouple_birth_action and 'dist_prior' in step:
            dp = step['dist_prior'][:, 0]
            masks = (
                (delta >= min_delta) & (dp < birth_dist_threshold),   # add_refine
                (delta >= min_delta) & (dp >= birth_dist_threshold),  # add_birth
                delta <= -min_delta,                                  # erase
            )
        else:
            masks = (delta >= min_delta, delta <= -min_delta)

        for action_mask in masks:
            sel = action_mask & valid_mask
            if sel.any():
                total = total + (ce * sel).sum() / sel.sum().clamp_min(1)
                terms += 1

    if terms == 0:
        return steps[0]['accept_logits'].sum() * 0.0
    return total / terms


class OverLoCKDinoLoss(nn.Module):
    """联合/分阶段损失，支持 joint / proposal_only / accept_only。"""

    def __init__(
        self,
        rgb_aux_weight: float = 1.0,
        proposal_weight: float = 1.0,
        accept_weight: float = 0.5,
        birth_aux_weight: float = 0.6,
        center_aux_weight: float = 0.5,
        error_focus_weight: float = 3.0,
        clean_preserve_weight: float = 0.75,
        boundary_weight: float = 1.0,
        use_focal_tversky: bool = True,
        tversky_alpha: float = 0.35,
        tversky_beta: float = 0.65,
        tversky_gamma: float = 1.33,
        decouple_birth_action: bool = False,
    ):
        super().__init__()
        self.rgb_aux_weight = float(rgb_aux_weight)
        self.proposal_weight = float(proposal_weight)
        self.accept_weight = float(accept_weight)
        self.birth_aux_weight = float(birth_aux_weight)
        self.center_aux_weight = float(center_aux_weight)
        self.error_focus_weight = float(error_focus_weight)
        self.clean_preserve_weight = float(clean_preserve_weight)
        self.boundary_weight = float(boundary_weight)
        self.use_focal_tversky = bool(use_focal_tversky)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_gamma = float(tversky_gamma)
        self.decouple_birth_action = bool(decouple_birth_action)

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
            loss_accept = decoupled_accept_loss(
                steps, reference, valid, decouple_birth_action=self.decouple_birth_action
            )
            z = loss_accept.new_zeros(())
            return loss_accept, {
                'total_loss': loss_accept.detach(),
                'rgb_aux_loss': z,
                'proposal_loss': z,
                'birth_loss': z,
                'center_loss': z,
                'accept_loss': loss_accept.detach(),
            }

        loss_rgb = rgb_auxiliary_loss(
            rgb_logits,
            reference,
            valid,
            use_focal_tversky=self.use_focal_tversky,
            tversky_alpha=self.tversky_alpha,
            tversky_beta=self.tversky_beta,
            tversky_gamma=self.tversky_gamma,
        )

        prop_sum = rgb_logits.new_zeros((), dtype=torch.float32)
        birth_sum = rgb_logits.new_zeros((), dtype=torch.float32)
        birth_cnt = 0
        for step in steps:
            pstats = proposal_correction_loss(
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
            prop_sum = prop_sum + pstats['proposal_total']
            if 'birth_logits' in step and self.birth_aux_weight > 0:
                birth_sum = birth_sum + birth_discovery_loss(
                    step['birth_logits'],
                    step['before'],
                    reference,
                    valid,
                )
                birth_cnt += 1

        loss_prop = prop_sum / len(steps)
        loss_birth = (birth_sum / birth_cnt) if birth_cnt > 0 else rgb_logits.new_zeros(())

        if 'center_logits' in rollout_result and center_target is not None and self.center_aux_weight > 0:
            loss_center = instance_center_loss(rollout_result['center_logits'], center_target, valid)
        else:
            loss_center = rgb_logits.new_zeros(())

        total = (
            self.rgb_aux_weight * loss_rgb
            + self.proposal_weight * loss_prop
            + self.birth_aux_weight * loss_birth
            + self.center_aux_weight * loss_center
        )
        if stage == 'joint':
            loss_accept = decoupled_accept_loss(
                steps, reference, valid, decouple_birth_action=self.decouple_birth_action
            )
            total = total + self.accept_weight * loss_accept
        else:
            loss_accept = rgb_logits.new_zeros(())

        return total, {
            'total_loss': total.detach(),
            'rgb_aux_loss': loss_rgb.detach(),
            'proposal_loss': loss_prop.detach(),
            'birth_loss': loss_birth.detach(),
            'center_loss': loss_center.detach(),
            'accept_loss': loss_accept.detach(),
        }
