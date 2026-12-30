"""Unchanged X cascade losses and auxiliary BONAI supervision."""
import torch
from torch.nn import functional as F
from models_x import unpad_hw, warp_with_pixel_flow

def _sobel_grad_l1(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dy_p, dy_t = prob[:, :, 1:, :] - prob[:, :, :-1, :], target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_p, dx_t = prob[:, :, :, 1:] - prob[:, :, :, :-1], target[:, :, :, 1:] - target[:, :, :, :-1]
    vy, vx = mask[:, :, 1:, :], mask[:, :, :, 1:]
    return 0.5 * (
        ((dy_p - dy_t).abs() * vy).sum() / vy.sum().clamp_min(1.0)
        + ((dx_p - dx_t).abs() * vx).sum() / vx.sum().clamp_min(1.0)
    )


def _bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    m = (valid > 0.5).float()
    t = target.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), t, reduction='none')
    loss_bce = (bce * m).sum() / m.sum().clamp_min(1.0)
    p = torch.sigmoid(logits.float()) * m
    tm = t * m
    inter = (p * tm).sum(dim=(1, 2, 3))
    denom = (p + tm).sum(dim=(1, 2, 3))
    loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return loss_bce + loss_dice


def _compute_aux_3d_loss(
    aux_3d: dict | None,
    target: torch.Tensor,
    valid: torch.Tensor,
    phys_offset_s4: torch.Tensor | None,
    phys_facade_s4: torch.Tensor | None,
    has_phys: torch.Tensor | None,
) -> torch.Tensor:
    z = target.new_zeros((), dtype=torch.float32)
    if aux_3d is None or phys_offset_s4 is None or has_phys is None:
        return z
    if not bool((has_phys > 0.5).any().item()):
        return z

    h4, w4 = aux_3d['offset_s4'].shape[-2:]
    m_s4 = (F.interpolate((valid > 0.5).float(), size=(h4, w4), mode='nearest') > 0.5).float()
    t_s4 = (F.interpolate(target.float(), size=(h4, w4), mode='area') >= 0.45).float()
    hp = (has_phys.view(-1, 1, 1, 1) > 0.5).float()
    m_p = m_s4 * hp
    fg_p = t_s4 * m_p

    off_gt = F.interpolate(phys_offset_s4.float(), size=(h4, w4), mode='bilinear', align_corners=False)
    off_l1 = F.smooth_l1_loss(aux_3d['offset_s4'].float(), off_gt, reduction='none').mean(dim=1, keepdim=True)
    loss = 0.25 * ((off_l1 * fg_p).sum() / fg_p.sum().clamp_min(1.0))

    mean_off = (off_gt * fg_p).sum(dim=(2, 3)) / fg_p.sum(dim=(2, 3)).clamp_min(1.0)
    vt = (mean_off.norm(dim=1) > 1.0) & (has_phys.view(-1) > 0.5)
    if bool(vt.any().item()):
        loss = loss + 0.20 * (1.0 - (aux_3d['scene_tilt'].float()[vt] * F.normalize(mean_off[vt], dim=1, eps=1e-6)).sum(dim=1)).mean()

    if phys_facade_s4 is not None:
        fac_gt = (F.interpolate(phys_facade_s4.float(), size=(h4, w4), mode='nearest') >= 0.5).float()
        loss = loss + 0.30 * ((F.binary_cross_entropy_with_logits(aux_3d['facade_logits_s4'].float(), fac_gt, reduction='none') * m_p).sum() / m_p.sum().clamp_min(1.0))

    fp_gt = (warp_with_pixel_flow(t_s4, -off_gt / 4.0) >= 0.5).float()
    loss = loss + 0.25 * ((F.binary_cross_entropy_with_logits(aux_3d['footprint_logits_s4'].float(), fp_gt, reduction='none') * m_p).sum() / m_p.sum().clamp_min(1.0))
    return loss


def compute_cascade_step_loss(
    out: dict,
    prior: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    phys_offset_s4: torch.Tensor | None = None,
    phys_facade_s4: torch.Tensor | None = None,
    has_phys: torch.Tensor | None = None,
    is_step1: bool = False,
) -> torch.Tensor:
    """纯净聚焦多尺度直接重建损失（float32，彻底位于 autocast 之外）。"""
    hw = out['hw']
    l1 = unpad_hw(out['l1'], hw).float()
    H_p, W_p = out['l1'].shape[-2:]
    l4 = unpad_hw(F.interpolate(out['l4'].float(), size=(H_p, W_p), mode='bilinear', align_corners=False), hw)
    l8 = unpad_hw(F.interpolate(out['l8'].float(), size=(H_p, W_p), mode='bilinear', align_corners=False), hw)

    m = (valid > 0.5).float()
    t = target.float()
    p1 = torch.sigmoid(l1)

    loss_l1 = ((p1 - t).abs() * m).sum() / m.sum().clamp_min(1.0)
    loss_g = _sobel_grad_l1(p1, t, m)
    loss = (
        _bce_dice_loss(l1, t, valid)
        + 0.50 * _bce_dice_loss(l4, t, valid)
        + 0.25 * _bce_dice_loss(l8, t, valid)
        + 0.50 * loss_l1
        + 2.00 * loss_g
    )

    # 轻量 CLEAN 样本保真锚定（仅对无错 CLEAN 样本生效，绝不束缚错标样本纠错）
    err_sum = ((prior.float() - t).abs() * m).sum(dim=(1, 2, 3))
    fg_sum = (t * m).sum(dim=(1, 2, 3)).clamp_min(1.0)
    is_clean = (err_sum / fg_sum < 0.005).float().view(-1, 1, 1, 1)
    clean_m = is_clean * m
    if float(clean_m.sum().item()) > 1.0:
        loss = loss + 0.50 * (((p1 - prior.float()).abs() * clean_m).sum() / clean_m.sum())

    # S0 训练期 3D 视差显式解耦损失（仅 BONAI 样本，推理期 0 开销）
    if 'aux_3d' in out:
        loss = loss + 0.25 * _compute_aux_3d_loss(out['aux_3d'], target, valid, phys_offset_s4, phys_facade_s4, has_phys)

    # X4 专属：先验条件化三层软背景剥离监督 [0:roof, 1:distractor(facade/hard-neg), 2:clean_bg]
    if 'peel_logits_s4' in out:
        pl = out['peel_logits_s4'].float()
        h4, w4 = pl.shape[-2:]
        t_s4 = (F.interpolate(t, size=(h4, w4), mode='area') >= 0.45)
        m_s4 = (F.interpolate(m, size=(h4, w4), mode='nearest') > 0.5)
        pri_s4 = (F.interpolate(prior.float(), size=(h4, w4), mode='area') >= 0.45)
        p1_s4 = F.interpolate(p1.detach(), size=(h4, w4), mode='area')
        # 干扰类 = (BONAI 立面真值) OR (空白区被模型误判 >0.20 的硬负例)
        distractor = (~t_s4) & (~pri_s4) & (p1_s4 > 0.20)
        if phys_facade_s4 is not None and has_phys is not None and bool((has_phys > 0.5).any().item()):
            fac_s4 = (F.interpolate(phys_facade_s4.float(), size=(h4, w4), mode='nearest') >= 0.5) & (has_phys.view(-1, 1, 1, 1) > 0.5)
            distractor = distractor | (fac_s4 & (~t_s4))
        cls_tgt = torch.full((t_s4.shape[0], h4, w4), 2, device=t.device, dtype=torch.long)
        cls_tgt[distractor[:, 0]] = 1
        cls_tgt[t_s4[:, 0]] = 0
        ce = F.cross_entropy(pl, cls_tgt, reduction='none')
        vm = m_s4[:, 0].float()
        loss = loss + 0.20 * ((ce * vm).sum() / vm.sum().clamp_min(1.0))

    return loss


