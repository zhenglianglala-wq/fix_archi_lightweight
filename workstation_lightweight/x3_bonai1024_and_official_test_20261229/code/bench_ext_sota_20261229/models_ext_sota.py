"""Extended Paper Baselines & Top-Venue Mask Refinement SOTA (Native BONAI 1024x1024).

Implements 4 trainable models (to pair with existing Raw VMamba-T, Raw OverLoCK-T, CascadePSP, CRM,
SegRefiner, and official SAMRefiner ICLR 2025 -> 3 Raw Backbones + 7 SOTA total!):
1. RawHRNetW18UNetCorrector (`raw_hrnet_w18_bonai1024`):
   Exact same HRNet-W18 backbone as X3 (3ch RGB only, hrnetv2_w32 structured slice init) + plain
   late-fusion U-Net decoder (symmetric with Raw VMamba-T + UNet and Raw OverLoCK-T + UNet).
2. PointRendCorrector (`sota_pointrend_cvpr2020_bonai1024`, CVPR 2020, Kirillov et al.):
   ResNet-50 FPN + iterative uncertain-point oversampling & importance sampling + shared 3-layer MLP.
3. SegFixCorrector (`sota_segfix_eccv2020_bonai1024`, ECCV 2020, Yuan et al.):
   Model-agnostic HRNet-W18 boundary detector + interior direction vector field warping boundary pixels.
4. MaskTransfinerCorrector (`sota_masktransfiner_cvpr2022_bonai1024`, CVPR 2022, Ke et al.):
   ResNet-50 FPN + incoherent/error-region detector + sparse quadtree 3-layer Multi-Head Transformer.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
import timm
import torch
from torch import nn
from torch.nn import functional as F
import torchvision.models as tv_models


def _pad32(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    return x, (h, w)


def _unpad(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    return x[..., : hw[0], : hw[1]]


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


def _load_hrnet_w18_from_w32_slice(pretrained_w32_file: str | None) -> tuple[nn.Module, str]:
    net = timm.create_model('hrnet_w18', pretrained=False, features_only=True, out_indices=(0, 1, 2, 3, 4))
    info = 'timm_hrnet_w18_3ch(scratch)'
    if pretrained_w32_file and Path(pretrained_w32_file).exists():
        sd_raw = torch.load(pretrained_w32_file, map_location='cpu', weights_only=False)
        if isinstance(sd_raw, dict) and 'state_dict' in sd_raw:
            sd_raw = sd_raw['state_dict']
        my_sd = net.state_dict()
        loaded_sd = {}
        exact, sliced = 0, 0
        for k, v in my_sd.items():
            if k not in sd_raw:
                continue
            src = sd_raw[k]
            if src.shape == v.shape:
                loaded_sd[k] = src
                exact += 1
            elif src.ndim == v.ndim and all(s >= t for s, t in zip(src.shape, v.shape)):
                sl = tuple(slice(0, t) for t in v.shape)
                loaded_sd[k] = src[sl].clone()
                sliced += 1
        net.load_state_dict(loaded_sd, strict=False)
        info = f'timm_hrnet_w18_3ch(w32_sliced:{exact + sliced}/{len(my_sd)},exact:{exact})'
    return net, info


def _load_resnet50_backbone(resnet50_ckpt: str | None, in_ch: int = 3) -> nn.Module:
    backbone = tv_models.resnet50(weights=None)
    if resnet50_ckpt and Path(resnet50_ckpt).exists():
        sd = torch.load(resnet50_ckpt, map_location='cpu', weights_only=False)
        backbone.load_state_dict(sd, strict=False)
    if in_ch != 3:
        old = backbone.conv1
        new_c = nn.Conv2d(in_ch, old.out_channels, kernel_size=old.kernel_size, stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            new_c.weight.zero_()
            new_c.weight[:, :3].copy_(old.weight)
        backbone.conv1 = new_c
    return backbone


def _conv_gn_relu(in_c: int, out_c: int, k: int = 3) -> nn.Sequential:
    g = 16 if out_c % 16 == 0 else (8 if out_c % 8 == 0 else 4)
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, padding=k // 2, bias=False),
        nn.GroupNorm(g, out_c),
        nn.ReLU(inplace=True),
    )


# =============================================================================
# 1. Raw Backbone Baseline: Raw HRNet-W18 + Plain Late-Fusion UNet (X3's exact backbone)
# =============================================================================


class _UNetUpBlock(nn.Module):
    def __init__(self, in_c: int, skip_c: int, out_c: int):
        super().__init__()
        self.block = nn.Sequential(
            _conv_gn_relu(in_c + skip_c, out_c, 3),
            _conv_gn_relu(out_c, out_c, 3),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
        return self.block(x)


class RawHRNetW18UNetCorrector(nn.Module):
    """原生 HRNet-W18 (纯 3ch RGB) + 最简后融合 U-Net 基线（与 Raw VMamba-T / Raw OverLoCK-T 严格对称）。"""

    def __init__(self, pretrained_w32_file: str | None = None):
        super().__init__()
        self.encoder, self.backbone_info = _load_hrnet_w18_from_w32_slice(pretrained_w32_file)
        chs = list(self.encoder.feature_info.channels())  # [64, 128, 256, 512, 1024]
        self.up4 = _UNetUpBlock(chs[4] + 1, chs[3] + 1, 256)
        self.up3 = _UNetUpBlock(256, chs[2] + 1, 128)
        self.up2 = _UNetUpBlock(128, chs[1] + 1, 64)
        self.up1 = _UNetUpBlock(64, chs[0] + 1, 32)
        self.up0 = nn.Sequential(_conv_gn_relu(32 + 1, 16, 3), nn.Conv2d(16, 1, 1))
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def forward_logits(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        f0, f1, f2, f3, f4 = self.encoder(norm_rgb)

        def _cat_p(f: torch.Tensor) -> torch.Tensor:
            p = F.interpolate(pri_p, size=f.shape[-2:], mode='bilinear', align_corners=False).to(f.dtype)
            return torch.cat([f, p], dim=1)

        d = self.up4(_cat_p(f4), _cat_p(f3))
        d = self.up3(d, _cat_p(f2))
        d = self.up2(d, _cat_p(f1))
        d = self.up1(d, _cat_p(f0))
        d = F.interpolate(d, size=pri_p.shape[-2:], mode='bilinear', align_corners=False)
        logits = self.up0(torch.cat([d, pri_p.to(d.dtype)], dim=1))
        return _unpad(logits, hw)

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return _bce_dice_loss(self.forward_logits(rgb, prior), target, valid)

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(rgb, prior).float())


# =============================================================================
# 2. SOTA-4: PointRend (CVPR 2020, Kirillov et al.) — Uncertain-Point Implicit Rendering
# =============================================================================


def _sample_points_2d(feat: torch.Tensor, coords_norm: torch.Tensor) -> torch.Tensor:
    """Sample [B, C, H, W] at normalized coords [B, N, 2] in [-1, 1] -> [B, C, N]."""
    grid = coords_norm.unsqueeze(2)  # [B, N, 1, 2]
    out = F.grid_sample(feat.float(), grid.float(), mode='bilinear', align_corners=False)
    return out.squeeze(-1)  # [B, C, N]


class PointRendCorrector(nn.Module):
    """PointRend (CVPR 2020): ResNet-50 FPN coarse logits + uncertain-point importance sampling + shared MLP."""

    def __init__(self, resnet50_ckpt: str | None = None, fpn_dim: int = 128, num_train_points: int = 4096):
        super().__init__()
        bb = _load_resnet50_backbone(resnet50_ckpt, in_ch=4)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = bb.layer1, bb.layer2, bb.layer3, bb.layer4
        self.lat4 = nn.Conv2d(2048, fpn_dim, 1)
        self.lat3 = nn.Conv2d(1024, fpn_dim, 1)
        self.lat2 = nn.Conv2d(512, fpn_dim, 1)
        self.lat1 = nn.Conv2d(256, fpn_dim, 1)
        self.fpn_smooth = _conv_gn_relu(fpn_dim, fpn_dim, 3)

        # Coarse head at s8/s4
        self.coarse_head = nn.Sequential(_conv_gn_relu(fpn_dim * 2 + 1, fpn_dim, 3), nn.Conv2d(fpn_dim, 1, 1))
        # Fine feature projection at s4 + s2 edge skip
        self.edge_s2 = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
        )
        # PointRend shared 3-layer 1x1 MLP: input = [fine_fpn(128), fine_s2(32), coarse_logit(1), prior(1)]
        pt_in = fpn_dim + 32 + 2
        self.point_head = nn.Sequential(
            nn.Conv1d(pt_in, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 1, 1),
        )
        self.num_train_points = num_train_points
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def _extract(self, rgb_p: torch.Tensor, pri_p: torch.Tensor):
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        x4 = torch.cat([norm_rgb, pri_p.to(norm_rgb.dtype)], dim=1)
        f_s2 = self.edge_s2(x4)
        c1 = self.layer1(self.stem(x4))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode='bilinear', align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode='bilinear', align_corners=False)
        fine_s4 = self.fpn_smooth(p1)

        p2_up = F.interpolate(p2, size=fine_s4.shape[-2:], mode='bilinear', align_corners=False)
        pri_s4 = F.interpolate(pri_p, size=fine_s4.shape[-2:], mode='bilinear', align_corners=False).to(fine_s4.dtype)
        coarse_s4 = self.coarse_head(torch.cat([fine_s4, p2_up, pri_s4], dim=1))
        return coarse_s4, fine_s4, f_s2

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        coarse_s4, fine_s4, f_s2 = self._extract(rgb_p, pri_p)
        coarse_full = _unpad(F.interpolate(coarse_s4.float(), size=rgb_p.shape[-2:], mode='bilinear', align_corners=False), hw)
        loss_coarse = _bce_dice_loss(coarse_full, target, valid)

        # PointRend oversampling (k=3) + importance sampling (beta=0.75 uncertain + 0.25 uniform)
        b = rgb.shape[0]
        n_pts = self.num_train_points
        n_imp = int(n_pts * 0.75)
        n_rand = n_pts - n_imp
        cand = torch.rand((b, n_pts * 3, 2), device=rgb.device) * 2.0 - 1.0  # [-1, 1]
        with torch.no_grad():
            c_logits = _sample_points_2d(coarse_s4.detach(), cand)  # [B, 1, 3N]
            uncertainty = -c_logits.abs().squeeze(1)  # higher = closer to 0 (more uncertain)
            top_idx = torch.topk(uncertainty, k=n_imp, dim=1).indices  # [B, n_imp]
            imp_coords = torch.gather(cand, 1, top_idx.unsqueeze(-1).expand(-1, -1, 2))
            rand_coords = torch.rand((b, n_rand, 2), device=rgb.device) * 2.0 - 1.0
            coords = torch.cat([imp_coords, rand_coords], dim=1)  # [B, N, 2]

        # Sample features & GT at coords in unpadded [H, W] normalized grid
        pt_f4 = _sample_points_2d(fine_s4, coords)
        pt_f2 = _sample_points_2d(f_s2, coords)
        pt_c = _sample_points_2d(coarse_s4, coords)
        pt_p = _sample_points_2d(pri_p, coords)
        pt_logits = self.point_head(torch.cat([pt_f4, pt_f2, pt_c, pt_p], dim=1))  # [B, 1, N]

        tgt_p, _ = _pad32(target)
        val_p, _ = _pad32(valid)
        pt_tgt = (_sample_points_2d(tgt_p, coords) >= 0.5).float()
        pt_val = (_sample_points_2d(val_p, coords) > 0.5).float()
        pt_bce = F.binary_cross_entropy_with_logits(pt_logits.float(), pt_tgt, reduction='none')
        loss_pt = (pt_bce * pt_val).sum() / pt_val.sum().clamp_min(1.0)
        return loss_coarse + loss_pt

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        coarse_s4, fine_s4, f_s2 = self._extract(rgb_p, pri_p)
        b, _, hp, wp = rgb_p.shape

        # Iterative PointRend subdivision: s4 -> s2 -> s1
        logits = coarse_s4.float()
        for scale_div, k_ratio in ((2, 0.15), (1, 0.10)):
            th, tw = hp // scale_div, wp // scale_div
            logits = F.interpolate(logits, size=(th, tw), mode='bilinear', align_corners=False)
            flat = logits.view(b, -1)
            k = min(flat.shape[1], max(2048, int(th * tw * k_ratio)))
            idx = torch.topk(-flat.abs(), k=k, dim=1).indices  # [B, k]
            ys = (idx // tw).float()
            xs = (idx % tw).float()
            gx = (xs + 0.5) / float(tw) * 2.0 - 1.0
            gy = (ys + 0.5) / float(th) * 2.0 - 1.0
            coords = torch.stack([gx, gy], dim=-1)  # [B, k, 2]

            pt_f4 = _sample_points_2d(fine_s4, coords)
            pt_f2 = _sample_points_2d(f_s2, coords)
            pt_c = _sample_points_2d(logits, coords)
            pt_p = _sample_points_2d(pri_p, coords)
            refined = self.point_head(torch.cat([pt_f4, pt_f2, pt_c, pt_p], dim=1)).squeeze(1).float()
            flat.scatter_(1, idx, refined)
            logits = flat.view(b, 1, th, tw)

        return torch.sigmoid(_unpad(logits, hw))


# =============================================================================
# 3. SOTA-5: SegFix (ECCV 2020, Yuan et al.) — Model-Agnostic Boundary + Direction Field
# =============================================================================


def _compute_segfix_targets_batch(target: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 3px GT boundary mask and interior offset vector (dx, dy) in pixels via EDT."""
    t_np = (target.detach().cpu().numpy() >= 0.5)
    v_np = (valid.detach().cpu().numpy() > 0.5)
    b, _, h, w = t_np.shape
    bnd_out = np.zeros((b, 1, h, w), dtype=np.float32)
    off_out = np.zeros((b, 2, h, w), dtype=np.float32)
    st5 = np.ones((5, 5), dtype=bool)
    st3 = np.ones((3, 3), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    for i in range(b):
        gt = t_np[i, 0]
        # 3px boundary band around foreground edges
        dil = binary_dilation(gt, structure=st5)
        ero = binary_erosion(gt, structure=st3, border_value=0)
        bnd = (dil ^ ero) & v_np[i, 0]
        bnd_out[i, 0] = bnd.astype(np.float32)

        # Interior pixels = non-boundary pixels (either deep fg or deep bg)
        # For fg boundary pixel -> nearest deep fg pixel; for bg boundary pixel -> nearest deep bg pixel
        deep_fg = gt & (~bnd)
        deep_bg = (~gt) & (~bnd)
        dx = np.zeros((h, w), dtype=np.float32)
        dy = np.zeros((h, w), dtype=np.float32)
        if deep_fg.any():
            _, inds = distance_transform_edt(~deep_fg, return_indices=True)
            fg_b = bnd & gt
            dy[fg_b] = inds[0][fg_b] - yy[fg_b]
            dx[fg_b] = inds[1][fg_b] - xx[fg_b]
        if deep_bg.any():
            _, inds = distance_transform_edt(~deep_bg, return_indices=True)
            bg_b = bnd & (~gt)
            dy[bg_b] = inds[0][bg_b] - yy[bg_b]
            dx[bg_b] = inds[1][bg_b] - xx[bg_b]
        off_out[i, 0] = np.clip(dx, -12.0, 12.0)
        off_out[i, 1] = np.clip(dy, -12.0, 12.0)

    return (
        torch.from_numpy(bnd_out).to(target.device),
        torch.from_numpy(off_out).to(target.device),
    )


def _warp_mask_by_pixel_offset(mask: torch.Tensor, offset_px: torch.Tensor) -> torch.Tensor:
    b, _, h, w = mask.shape
    ys = torch.linspace(-1.0, 1.0, h, device=mask.device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, w, device=mask.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    base = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    dx = offset_px[:, 0].float() * (2.0 / max(1, w - 1))
    dy = offset_px[:, 1].float() * (2.0 / max(1, h - 1))
    grid = torch.stack([base[..., 0] + dx, base[..., 1] + dy], dim=-1)
    return F.grid_sample(mask.float(), grid, mode='bilinear', padding_mode='border', align_corners=True)


class SegFixCorrector(nn.Module):
    """SegFix (ECCV 2020): HRNet-W18 (3ch RGB) predicts boundary mask + interior offset field to warp coarse masks."""

    def __init__(self, pretrained_w32_file: str | None = None, max_offset: float = 12.0):
        super().__init__()
        self.encoder, self.backbone_info = _load_hrnet_w18_from_w32_slice(pretrained_w32_file)
        chs = list(self.encoder.feature_info.channels())  # [64, 128, 256, 512, 1024]
        self.fuse = nn.Sequential(
            _conv_gn_relu(sum(chs[1:]), 256, 1),
            _conv_gn_relu(256, 128, 3),
        )
        self.bnd_head = nn.Sequential(_conv_gn_relu(128, 64, 3), nn.Conv2d(64, 1, 1))
        self.dir_head = nn.Sequential(_conv_gn_relu(128, 64, 3), nn.Conv2d(64, 2, 1))
        self.max_offset = float(max_offset)
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def _predict_geom(self, rgb_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        _, f1, f2, f3, f4 = self.encoder(norm_rgb)
        t = f1.shape[-2:]
        cat = torch.cat([
            f1,
            F.interpolate(f2, size=t, mode='bilinear', align_corners=False),
            F.interpolate(f3, size=t, mode='bilinear', align_corners=False),
            F.interpolate(f4, size=t, mode='bilinear', align_corners=False),
        ], dim=1)
        feat = self.fuse(cat)
        bnd_logits = F.interpolate(self.bnd_head(feat).float(), size=rgb_p.shape[-2:], mode='bilinear', align_corners=False)
        dir_offset = F.interpolate(torch.tanh(self.dir_head(feat).float()) * self.max_offset, size=rgb_p.shape[-2:], mode='bilinear', align_corners=False)
        return bnd_logits, dir_offset

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        bnd_logits_p, dir_off_p = self._predict_geom(rgb_p)
        bnd_logits = _unpad(bnd_logits_p, hw)
        dir_off = _unpad(dir_off_p, hw)

        bnd_gt, off_gt = _compute_segfix_targets_batch(target, valid)
        loss_bnd = _bce_dice_loss(bnd_logits, bnd_gt, valid)

        bm = (bnd_gt > 0.5).float() * (valid > 0.5).float()
        l_dir = F.smooth_l1_loss(dir_off / 6.0, off_gt / 6.0, reduction='none').mean(dim=1, keepdim=True)
        loss_dir = (l_dir * bm).sum() / bm.sum().clamp_min(1.0)

        # End-to-end warped mask refinement consistency
        bnd_prob = torch.sigmoid(bnd_logits)
        warped = _warp_mask_by_pixel_offset(prior.float(), dir_off * bnd_prob)
        m = (valid > 0.5).float()
        loss_warp = ((warped - target.float()).abs() * m).sum() / m.sum().clamp_min(1.0)
        return loss_bnd + 1.5 * loss_dir + 1.0 * loss_warp

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        bnd_logits_p, dir_off_p = self._predict_geom(rgb_p)
        bnd_prob = torch.sigmoid(_unpad(bnd_logits_p, hw).float())
        dir_off = _unpad(dir_off_p, hw).float()
        # Model-agnostic SegFix boundary replacement: only replace pixels where predicted boundary prob >= 0.5
        gate = (bnd_prob >= 0.5).float()
        warped = _warp_mask_by_pixel_offset(prior.float(), dir_off * gate)
        return ((1.0 - gate) * prior.float() + gate * warped).clamp(0.0, 1.0)


# =============================================================================
# 4. SOTA-6: MaskTransfiner (CVPR 2022, Ke et al.) — Sparse Quadtree Transformer Refiner
# =============================================================================


def _sinusoidal_2d_pe(ys: torch.Tensor, xs: torch.Tensor, h: int, w: int, dim: int) -> torch.Tensor:
    """2D sinusoidal positional encoding for sparse node coordinates [B, K] -> [B, K, dim]."""
    half = dim // 2
    quarter = half // 2
    freq = torch.exp(torch.arange(quarter, device=ys.device, dtype=torch.float32) * (-math.log(10000.0) / max(1, quarter)))
    yn = (ys.float() / max(1, h - 1)) * 2.0 * math.pi
    xn = (xs.float() / max(1, w - 1)) * 2.0 * math.pi
    ay = yn.unsqueeze(-1) * freq
    ax = xn.unsqueeze(-1) * freq
    return torch.cat([ay.sin(), ay.cos(), ax.sin(), ax.cos()], dim=-1)


class MaskTransfinerCorrector(nn.Module):
    """MaskTransfiner (CVPR 2022): ResNet-50 FPN + Incoherent Region Detector + 3-Layer Quadtree Transformer."""

    def __init__(self, resnet50_ckpt: str | None = None, fpn_dim: int = 128, top_k: int = 1024):
        super().__init__()
        bb = _load_resnet50_backbone(resnet50_ckpt, in_ch=4)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = bb.layer1, bb.layer2, bb.layer3, bb.layer4
        self.lat4 = nn.Conv2d(2048, fpn_dim, 1)
        self.lat3 = nn.Conv2d(1024, fpn_dim, 1)
        self.lat2 = nn.Conv2d(512, fpn_dim, 1)
        self.lat1 = nn.Conv2d(256, fpn_dim, 1)
        self.s8_smooth = _conv_gn_relu(fpn_dim, fpn_dim, 3)
        self.s4_smooth = _conv_gn_relu(fpn_dim, fpn_dim, 3)

        self.coarse_s8 = nn.Conv2d(fpn_dim + 1, 1, 1)
        self.coarse_s4 = nn.Sequential(_conv_gn_relu(fpn_dim + 2, 64, 3), nn.Conv2d(64, 1, 1))
        self.incoh_head = nn.Sequential(_conv_gn_relu(fpn_dim + 2, 64, 3), nn.Conv2d(64, 1, 1))

        # Sparse Quadtree Transformer on top-K incoherent s4 nodes
        self.top_k = int(top_k)
        self.node_proj = nn.Linear(fpn_dim * 2 + 2, fpn_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=fpn_dim,
            nhead=4,
            dim_feedforward=fpn_dim * 2,
            dropout=0.0,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.quadtree_transformer = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.node_delta = nn.Linear(fpn_dim, 1)

        # High-resolution s2 -> s1 sharpening head
        self.edge_s2 = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
        )
        self.s2_refine = nn.Sequential(_conv_gn_relu(32 + 2, 32, 3), nn.Conv2d(32, 1, 1))
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def _forward_all(self, rgb_p: torch.Tensor, pri_p: torch.Tensor):
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        x4 = torch.cat([norm_rgb, pri_p.to(norm_rgb.dtype)], dim=1)
        f_s2 = self.edge_s2(x4)
        c1 = self.layer1(self.stem(x4))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode='bilinear', align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode='bilinear', align_corners=False)
        f_s8 = self.s8_smooth(p2)
        f_s4 = self.s4_smooth(p1)

        pri_s8 = F.interpolate(pri_p, size=f_s8.shape[-2:], mode='bilinear', align_corners=False).to(f_s8.dtype)
        l_s8 = self.coarse_s8(torch.cat([f_s8, pri_s8], dim=1))
        l_s8_up = F.interpolate(l_s8, size=f_s4.shape[-2:], mode='bilinear', align_corners=False)
        pri_s4 = F.interpolate(pri_p, size=f_s4.shape[-2:], mode='bilinear', align_corners=False).to(f_s4.dtype)

        s4_in = torch.cat([f_s4, l_s8_up, pri_s4], dim=1)
        l_s4 = l_s8_up + self.coarse_s4(s4_in)
        incoh_logits = self.incoh_head(s4_in)

        # Select top-K incoherent quadtree nodes at s4 (K=1024 for 1024x1024, scaled for smaller sizes)
        b, c, h4, w4 = f_s4.shape
        k = min(h4 * w4, max(128, min(self.top_k, (h4 * w4) // 8)))
        incoh_score = torch.sigmoid(incoh_logits.float()).view(b, -1) + (
            (torch.sigmoid(l_s4.float()) - pri_s4.float()).abs().view(b, -1) * 0.5
        )
        top_idx = torch.topk(incoh_score, k=k, dim=1).indices  # [B, K]
        ys = top_idx // w4
        xs = top_idx % w4

        f_s8_up = F.interpolate(f_s8, size=(h4, w4), mode='bilinear', align_corners=False)
        gather_idx_c = top_idx.unsqueeze(1).expand(-1, c, -1)
        tok_s4 = torch.gather(f_s4.view(b, c, -1), 2, gather_idx_c).transpose(1, 2)  # [B, K, C]
        tok_s8 = torch.gather(f_s8_up.view(b, c, -1), 2, gather_idx_c).transpose(1, 2)
        tok_l = torch.gather(l_s4.view(b, 1, -1), 2, top_idx.unsqueeze(1)).transpose(1, 2)
        tok_p = torch.gather(pri_s4.view(b, 1, -1), 2, top_idx.unsqueeze(1)).transpose(1, 2)

        pe = _sinusoidal_2d_pe(ys, xs, h4, w4, c).to(tok_s4.dtype)
        tokens = self.node_proj(torch.cat([tok_s4, tok_s8, tok_l, tok_p], dim=-1)) + pe
        refined_tok = self.quadtree_transformer(tokens)
        delta_tok = self.node_delta(refined_tok).squeeze(-1).float()  # [B, K]

        # Scatter sparse transformer refinements back onto s4 logit map
        delta_map = torch.zeros((b, h4 * w4), device=rgb_p.device, dtype=torch.float32)
        delta_map.scatter_(1, top_idx, delta_tok)
        l_s4_ref = l_s4.float() + delta_map.view(b, 1, h4, w4)

        l_s2_up = F.interpolate(l_s4_ref, size=f_s2.shape[-2:], mode='bilinear', align_corners=False)
        pri_s2 = F.interpolate(pri_p.float(), size=f_s2.shape[-2:], mode='bilinear', align_corners=False)
        l_s2 = l_s2_up + self.s2_refine(torch.cat([f_s2.float(), l_s2_up, pri_s2], dim=1))
        l_full = F.interpolate(l_s2, size=rgb_p.shape[-2:], mode='bilinear', align_corners=False)
        return l_full, l_s4_ref, l_s8, incoh_logits

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        l_full_p, l_s4_p, l_s8_p, incoh_p = self._forward_all(rgb_p, pri_p)
        l_full = _unpad(l_full_p, hw)
        l_s4 = _unpad(F.interpolate(l_s4_p.float(), size=rgb_p.shape[-2:], mode='bilinear', align_corners=False), hw)
        l_s8 = _unpad(F.interpolate(l_s8_p.float(), size=rgb_p.shape[-2:], mode='bilinear', align_corners=False), hw)

        # Incoherent region GT: pixels where prior != target OR near GT roof boundary
        h4, w4 = incoh_p.shape[-2:]
        t_p, _ = _pad32(target)
        v_p, _ = _pad32(valid)
        t_s4 = (F.interpolate(t_p.float(), size=(h4, w4), mode='area') >= 0.45).float()
        p_s4 = (F.interpolate(pri_p.float(), size=(h4, w4), mode='area') >= 0.45).float()
        v_s4 = (F.interpolate(v_p.float(), size=(h4, w4), mode='nearest') > 0.5).float()
        bnd_s4 = (F.max_pool2d(t_s4, 3, 1, 1) - (-F.max_pool2d(-t_s4, 3, 1, 1))).clamp(0.0, 1.0)
        incoh_gt = ((t_s4 - p_s4).abs() > 0.5).float().maximum(bnd_s4)

        return (
            _bce_dice_loss(l_full, target, valid)
            + 0.40 * _bce_dice_loss(l_s4, target, valid)
            + 0.20 * _bce_dice_loss(l_s8, target, valid)
            + 0.30 * _bce_dice_loss(incoh_p, incoh_gt, v_s4)
        )

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        l_full_p, _, _, _ = self._forward_all(rgb_p, pri_p)
        return torch.sigmoid(_unpad(l_full_p, hw).float())


# =============================================================================
# 5. SOTA-7: BPR (CVPR 2021, Tang et al.) — Boundary Patch Refinement
# =============================================================================


class _PatchUNet(nn.Module):
    """High-resolution 64x64 boundary patch refinement network (HRNet/ResUNet-style)."""

    def __init__(self, in_ch: int = 4, base: int = 48):
        super().__init__()
        self.e1 = nn.Sequential(_conv_gn_relu(in_ch, base, 3), _conv_gn_relu(base, base, 3))
        self.e2 = nn.Sequential(nn.MaxPool2d(2), _conv_gn_relu(base, base * 2, 3), _conv_gn_relu(base * 2, base * 2, 3))
        self.e3 = nn.Sequential(nn.MaxPool2d(2), _conv_gn_relu(base * 2, base * 4, 3), _conv_gn_relu(base * 4, base * 4, 3))
        self.e4 = nn.Sequential(nn.MaxPool2d(2), _conv_gn_relu(base * 4, base * 8, 3), _conv_gn_relu(base * 8, base * 8, 3))
        self.u3 = _UNetUpBlock(base * 8, base * 4, base * 4)
        self.u2 = _UNetUpBlock(base * 4, base * 2, base * 2)
        self.u1 = _UNetUpBlock(base * 2, base, base)
        self.head = nn.Conv2d(base + 1, 1, 1)

    def forward(self, x4: torch.Tensor) -> torch.Tensor:
        pri = x4[:, 3:4]
        s1 = self.e1(x4)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        d = self.u3(s4, s3)
        d = self.u2(d, s2)
        d = self.u1(d, s1)
        return self.head(torch.cat([d, pri.to(d.dtype)], dim=1))


class BPRCorrector(nn.Module):
    """BPR (CVPR 2021, Tang et al.): Extract high-res 64x64 boundary patches around coarse mask contours,
    refine each boundary patch via a dedicated high-res Patch-UNet, and reassemble with smooth blending."""

    def __init__(self, patch_size: int = 64, train_patches: int = 24, stride: int = 48):
        super().__init__()
        self.patch_size = int(patch_size)
        self.train_patches = int(train_patches)
        self.stride = int(stride)
        self.patch_net = _PatchUNet(in_ch=4, base=48)
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def _crop_patches(self, tensor: torch.Tensor, centers_yx: list[tuple[int, int]]) -> torch.Tensor:
        """Crop [N, C, P, P] patches from single image [1, C, H, W] with reflection-clamped bounds."""
        _, c, h, w = tensor.shape
        p = self.patch_size
        half = p // 2
        crops = []
        for cy, cx in centers_yx:
            y0 = max(0, min(h - p, int(cy) - half))
            x0 = max(0, min(w - p, int(cx) - half))
            crops.append(tensor[:, :, y0 : y0 + p, x0 : x0 + p])
        return torch.cat(crops, dim=0)

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, _, h, w = rgb.shape
        norm_rgb = (rgb - self.rgb_mean) / self.rgb_std
        x4 = torch.cat([norm_rgb, prior.to(norm_rgb.dtype)], dim=1)
        p = self.patch_size
        all_x, all_t, all_v = [], [], []

        for i in range(b):
            pri_b = (prior[i, 0] >= 0.5).float()
            dil = F.max_pool2d(pri_b[None, None], 5, 1, 2)[0, 0]
            ero = -F.max_pool2d(-pri_b[None, None], 5, 1, 2)[0, 0]
            bnd = (dil - ero) > 0.5
            err = ((prior[i, 0] - target[i, 0]).abs() > 0.5) & (valid[i, 0] > 0.5)
            cand_b = torch.nonzero(bnd, as_tuple=False)
            cand_e = torch.nonzero(err, as_tuple=False)

            centers: list[tuple[int, int]] = []
            n_bnd = int(self.train_patches * 0.65)
            n_err = self.train_patches - n_bnd
            if cand_b.shape[0] > 0:
                sel = torch.randint(0, cand_b.shape[0], (n_bnd,), device=rgb.device)
                for pt in cand_b[sel].tolist():
                    centers.append((pt[0], pt[1]))
            if cand_e.shape[0] > 0:
                sel = torch.randint(0, cand_e.shape[0], (n_err,), device=rgb.device)
                for pt in cand_e[sel].tolist():
                    centers.append((pt[0], pt[1]))
            while len(centers) < self.train_patches:
                centers.append((int(torch.randint(p // 2, max(p // 2 + 1, h - p // 2), (1,)).item()),
                                int(torch.randint(p // 2, max(p // 2 + 1, w - p // 2), (1,)).item())))

            all_x.append(self._crop_patches(x4[i : i + 1], centers))
            all_t.append(self._crop_patches(target[i : i + 1], centers))
            all_v.append(self._crop_patches(valid[i : i + 1], centers))

        px = torch.cat(all_x, dim=0)
        pt = torch.cat(all_t, dim=0)
        pv = torch.cat(all_v, dim=0)
        logits = self.patch_net(px)
        return _bce_dice_loss(logits, pt, pv)

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        b, _, h, w = rgb.shape
        norm_rgb = (rgb - self.rgb_mean) / self.rgb_std
        x4 = torch.cat([norm_rgb, prior.to(norm_rgb.dtype)], dim=1)
        p = self.patch_size
        st = self.stride
        out_probs = prior.float().clone()

        # Smooth cosine blend window for overlapping boundary patches
        win1d = torch.hann_window(p, periodic=False, device=rgb.device, dtype=torch.float32).clamp_min(0.1)
        win2d = (win1d[:, None] * win1d[None, :])[None, None]  # [1, 1, P, P]

        ys = list(range(0, max(1, h - p), st)) + [max(0, h - p)]
        xs = list(range(0, max(1, w - p), st)) + [max(0, w - p)]
        ys = sorted(set(ys))
        xs = sorted(set(xs))

        for i in range(b):
            pri_b = (prior[i, 0] >= 0.5).float()
            dil = F.max_pool2d(pri_b[None, None], 9, 1, 4)[0, 0]
            ero = -F.max_pool2d(-pri_b[None, None], 9, 1, 4)[0, 0]
            bnd = (dil - ero) > 0.5

            active_coords = []
            patches = []
            for y0 in ys:
                for x0 in xs:
                    if bnd[y0 : y0 + p, x0 : x0 + p].any():
                        active_coords.append((y0, x0))
                        patches.append(x4[i : i + 1, :, y0 : y0 + p, x0 : x0 + p])
            if not patches:
                continue

            acc_prob = torch.zeros((1, 1, h, w), device=rgb.device, dtype=torch.float32)
            acc_w = torch.zeros((1, 1, h, w), device=rgb.device, dtype=torch.float32)
            for s in range(0, len(patches), 64):
                batch_p = torch.cat(patches[s : s + 64], dim=0)
                pred_p = torch.sigmoid(self.patch_net(batch_p).float())
                for j, (y0, x0) in enumerate(active_coords[s : s + 64]):
                    acc_prob[:, :, y0 : y0 + p, x0 : x0 + p] += pred_p[j : j + 1] * win2d
                    acc_w[:, :, y0 : y0 + p, x0 : x0 + p] += win2d

            valid_p = acc_w > 1e-6
            blended = torch.where(valid_p, acc_prob / acc_w.clamp_min(1e-6), out_probs[i : i + 1])
            out_probs[i : i + 1] = blended

        return out_probs.clamp(0.0, 1.0)


def build_ext_sota_model(
    model_name: str,
    pretrained_w32_file: str | None = None,
    resnet50_ckpt: str | None = None,
) -> nn.Module:
    if model_name == 'raw_hrnet_w18':
        return RawHRNetW18UNetCorrector(pretrained_w32_file=pretrained_w32_file)
    if model_name == 'sota_pointrend':
        return PointRendCorrector(resnet50_ckpt=resnet50_ckpt)
    if model_name == 'sota_segfix':
        return SegFixCorrector(pretrained_w32_file=pretrained_w32_file)
    if model_name == 'sota_masktransfiner':
        return MaskTransfinerCorrector(resnet50_ckpt=resnet50_ckpt)
    if model_name == 'sota_bpr':
        return BPRCorrector(patch_size=64, train_patches=24, stride=48)
    raise ValueError(f'Unknown ext sota model: {model_name}')
