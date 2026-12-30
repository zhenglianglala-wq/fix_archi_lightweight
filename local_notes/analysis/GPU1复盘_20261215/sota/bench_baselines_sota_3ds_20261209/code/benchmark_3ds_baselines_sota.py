"""统一三数据集原生多尺寸口径：原始基线（VMamba-T / OverLoCK-T）与近几年纠错 SOTA（CRM / CascadePSP / SegRefiner）同场训练审核脚本。

严格遵循项目锁定协议：
- 三数据集联合训练：BONAI (4824) + WHU (1600/ep) + Inria (1600/ep) = 8024/ep，固定 mild85 (~75.6% 输入)
- 训练轮次：下限 10 轮、早停耐心 5 轮、无紧上限（max_epochs=60）
- 零蒸馏、零外部教师模型
- 原生生态多尺寸独立审核：BONAI 1024x1024、WHU 512x512、Inria 1024x1024
- 同时报告 raw direct (0.5 阈值无门控) 与 clean>=98% 校准阈值结果，公平对照
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader

# 将代码根加入 sys.path（支持本机与工作站目录结构）
_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
for _p in (str(_CODE_ROOT / 'light_correction'), str(_CODE_ROOT / 'unified_correction'), str(_CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _pad32(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph == 0 and pw == 0:
        return x, (h, w)
    return F.pad(x, (0, pw, 0, ph), mode='reflect'), (h, w)


def _unpad(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    return x[..., : hw[0], : hw[1]]


def _gn(c: int) -> nn.GroupNorm:
    g = min(8, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


def _sobel_grad_l1(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dy_p = prob[:, :, 1:, :] - prob[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_p = prob[:, :, :, 1:] - prob[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    vy = mask[:, :, 1:, :]
    vx = mask[:, :, :, 1:]
    ly = ((dy_p - dy_t).abs() * vy).sum() / vy.sum().clamp_min(1.0)
    lx = ((dx_p - dx_t).abs() * vx).sum() / vx.sum().clamp_min(1.0)
    return 0.5 * (ly + lx)


def _bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    m = (valid > 0.5).float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
    loss_bce = (bce * m).sum() / m.sum().clamp_min(1.0)
    prob = torch.sigmoid(logits.float()) * m
    tgt = target.float() * m
    inter = (prob * tgt).sum(dim=(1, 2, 3))
    denom = (prob + tgt).sum(dim=(1, 2, 3)).clamp_min(1.0)
    loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return loss_bce + loss_dice


# =============================================================================
# 1. 最原始基线：原生 VMamba-T / OverLoCK-T（0 自研纠错模块，纯官方预训练 + 极简 U-Net）
# =============================================================================


class RawBackboneUNetCorrector(nn.Module):
    """最原始基线：官方 ImageNet-1k 预训练 VMamba-T / OverLoCK-T + 最简 U-Net 解码，零自研模块。"""

    def __init__(self, encoder_name: str, pretrained_file: str | None = None, vendor_dir: str | None = None):
        super().__init__()
        from backbones import GenericUNetDecoder, OverLoCKTEncoder, VMambaTEncoder

        self.encoder_name = encoder_name
        if encoder_name == 'vmamba_t':
            self.encoder = VMambaTEncoder(vendor_dir=vendor_dir, pretrained_file=pretrained_file)
            enc_chs = list(VMambaTEncoder.out_channels)
        elif encoder_name == 'overlock_t':
            self.encoder = OverLoCKTEncoder(vendor_dir=vendor_dir, pretrained_file=pretrained_file)
            enc_chs = list(OverLoCKTEncoder.out_channels)
        else:
            raise ValueError(f'Unknown raw encoder: {encoder_name}')

        # 直接在每个有效尺度拼接 1 通道下采样 prior，无任何自研融合/门控/残差模块
        dec_in_chs = [enc_chs[0], enc_chs[1]] + [c + 1 for c in enc_chs[2:]]
        self.decoder = GenericUNetDecoder(dec_in_chs, decoder_channels=(256, 128, 64, 32, 16))
        self.head = nn.Conv2d(17, 1, kernel_size=1)
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward_logits(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        feats = self.encoder(norm_rgb)
        fused = [feats[0], feats[1]]
        for f in feats[2:]:
            p_ds = F.interpolate(pri_p, size=f.shape[-2:], mode='bilinear', align_corners=False)
            fused.append(torch.cat([f, p_ds.to(f.dtype)], dim=1))
        dec = self.decoder(fused)
        logits = self.head(torch.cat([dec, pri_p.to(dec.dtype)], dim=1))
        return _unpad(logits, hw)

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(rgb, prior)
        return _bce_dice_loss(logits, target, valid)

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(rgb, prior).float())


# =============================================================================
# 2. SOTA-1: CRM (CVPR 2022) — Continuous Refinement Model (~9.3M 轻量级)
# =============================================================================


class _ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.down = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.down(x), inplace=True)


class CRMCorrector(nn.Module):
    """CRM (CVPR 2022): Continuous Alignment Module (CAM) + 隐式连续坐标 MLP 纠错网络（约 9.3M）。"""

    def __init__(self, fpn_dim: int = 128):
        super().__init__()
        # 轻量 4 阶段编码器（4ch 输入 [RGB, coarse]，严格控制在 ~9.3M 同量级）
        self.stem = nn.Sequential(
            nn.Conv2d(4, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(_ResBlock(48, 64, stride=2), _ResBlock(64, 64))
        self.layer2 = nn.Sequential(_ResBlock(64, 128, stride=2), _ResBlock(128, 128))
        self.layer3 = nn.Sequential(_ResBlock(128, 256, stride=2), _ResBlock(256, 256))
        self.layer4 = nn.Sequential(_ResBlock(256, 384, stride=2), _ResBlock(384, 384))

        self.lat4 = nn.Conv2d(384, fpn_dim, 1)
        self.lat3 = nn.Conv2d(256, fpn_dim, 1)
        self.lat2 = nn.Conv2d(128, fpn_dim, 1)
        self.lat1 = nn.Conv2d(64, fpn_dim, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(fpn_dim * 4, fpn_dim, 3, padding=1, bias=False),
            _gn(fpn_dim),
            nn.ReLU(inplace=True),
        )

        # Continuous Alignment Module (CAM): 预测相对连续坐标偏移 (dx, dy) + 连续隐式 MLP
        self.offset_head = nn.Sequential(
            nn.Conv2d(fpn_dim + 4, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1),
        )
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)

        # 隐式连续坐标 MLP（输入：对齐多尺度特征 + 连续偏移 dx,dy + 高分 RGB & coarse）
        self.implicit_mlp = nn.Sequential(
            nn.Conv2d(fpn_dim + 2 + 48 + 4, 128, 1, bias=False),
            _gn(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 1, bias=False),
            _gn(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )
        self.aux_s4 = nn.Conv2d(fpn_dim, 1, 1)
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def _forward_all(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        x_in = torch.cat([norm_rgb, pri_p], dim=1)

        f0 = self.stem(x_in)  # s2
        f1 = self.layer1(f0)  # s4
        f2 = self.layer2(f1)  # s8
        f3 = self.layer3(f2)  # s16
        f4 = self.layer4(f3)  # s32

        p4 = self.lat4(f4)
        p3 = self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        p1 = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode='bilinear', align_corners=False)

        h4, w4 = p1.shape[-2:]
        fpn = self.smooth(
            torch.cat(
                [
                    p1,
                    F.interpolate(p2, size=(h4, w4), mode='bilinear', align_corners=False),
                    F.interpolate(p3, size=(h4, w4), mode='bilinear', align_corners=False),
                    F.interpolate(p4, size=(h4, w4), mode='bilinear', align_corners=False),
                ],
                dim=1,
            )
        )
        logits_s4 = self.aux_s4(fpn)

        # CAM 连续坐标对齐（在 s4 上预测连续偏移，经双线性 grid_sample 连续对齐到原图坐标）
        x_s4 = F.interpolate(x_in, size=(h4, w4), mode='bilinear', align_corners=False)
        delta_xy = torch.tanh(self.offset_head(torch.cat([fpn, x_s4], dim=1))) * 0.05  # 相对图像坐标偏移
        H, W = rgb_p.shape[-2:]
        delta_full = F.interpolate(delta_xy.float(), size=(H, W), mode='bilinear', align_corners=False)
        yy = torch.linspace(-1.0, 1.0, H, device=rgb.device, dtype=torch.float32)
        xx = torch.linspace(-1.0, 1.0, W, device=rgb.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        grid = torch.stack([gx + delta_full[:, 0], gy + delta_full[:, 1]], dim=-1).clamp(-1.0, 1.0)
        aligned_feat = F.grid_sample(fpn.float(), grid, mode='bilinear', padding_mode='border', align_corners=False)

        f0_up = F.interpolate(f0, size=(H, W), mode='bilinear', align_corners=False)
        mlp_in = torch.cat([aligned_feat.to(x_in.dtype), delta_full.to(x_in.dtype), f0_up, x_in], dim=1)
        logits_full = self.implicit_mlp(mlp_in)
        return _unpad(logits_full, hw), _unpad(F.interpolate(logits_s4, size=(H, W), mode='bilinear', align_corners=False), hw)

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        l_full, l_s4 = self._forward_all(rgb, prior)
        m = (valid > 0.5).float()
        loss_main = _bce_dice_loss(l_full, target, valid)
        loss_aux = _bce_dice_loss(l_s4, target, valid)
        prob = torch.sigmoid(l_full.float())
        loss_l1 = ((prob - target.float()).abs() * m).sum() / m.sum().clamp_min(1.0)
        loss_grad = _sobel_grad_l1(prob, target.float(), m)
        return loss_main + 0.4 * loss_aux + 0.5 * loss_l1 + 2.0 * loss_grad

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        l_full, _ = self._forward_all(rgb, prior)
        return torch.sigmoid(l_full.float())


# =============================================================================
# 3. SOTA-2: CascadePSP (CVPR 2020) — ResNet-50 + PPM 三级级联纠错 (~48M)
# =============================================================================


class _PPM(nn.Module):
    def __init__(self, in_c: int, out_c: int = 256, bins: tuple[int, ...] = (1, 2, 3, 6)):
        super().__init__()
        mid = in_c // len(bins)
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(b),
                    nn.Conv2d(in_c, mid, 1, bias=False),
                    _gn(mid),
                    nn.ReLU(inplace=True),
                )
                for b in bins
            ]
        )
        self.proj = nn.Sequential(
            nn.Conv2d(in_c + mid * len(bins), out_c, 3, padding=1, bias=False),
            _gn(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        outs = [x] + [F.interpolate(st(x), size=(h, w), mode='bilinear', align_corners=False) for st in self.stages]
        return self.proj(torch.cat(outs, dim=1))


class _CascadeRefinementModule(nn.Module):
    """CascadePSP 核心单步纠错单元：6ch 输入 [RGB, coarse, seg1, seg2] -> s8/s4/s1 三级渐进细化。"""

    def __init__(self, resnet50_ckpt: str | None = None):
        super().__init__()
        from torchvision.models import resnet50

        net = resnet50(weights=None)
        if resnet50_ckpt and Path(resnet50_ckpt).exists():
            sd = torch.load(resnet50_ckpt, map_location='cpu', weights_only=False)
            net.load_state_dict(sd, strict=False)

        # 扩展 conv1: 3ch -> 6ch，完整保留 ImageNet-1k 预训练权重
        old_conv = net.conv1
        new_conv = nn.Conv2d(6, old_conv.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3:] = 0.0
        self.conv1 = new_conv
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1  # s4, 256
        self.layer2 = net.layer2  # s8, 512
        self.layer3 = net.layer3  # s16, 1024
        self.layer4 = net.layer4  # s32, 2048

        self.ppm = _PPM(2048, 256)
        self.up_s8 = nn.Sequential(
            nn.Conv2d(256 + 1024 + 512, 256, 3, padding=1, bias=False),
            _gn(256),
            nn.ReLU(inplace=True),
        )
        self.pred_s8 = nn.Conv2d(256, 1, 1)

        self.up_s4 = nn.Sequential(
            nn.Conv2d(256 + 256 + 1, 128, 3, padding=1, bias=False),
            _gn(128),
            nn.ReLU(inplace=True),
        )
        self.pred_s4 = nn.Conv2d(128, 1, 1)

        self.up_s1 = nn.Sequential(
            nn.Conv2d(128 + 64 + 6 + 1, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.ReLU(inplace=True),
        )
        self.pred_s1 = nn.Conv2d(32, 1, 1)

    def forward(self, norm_rgb: torch.Tensor, coarse: torch.Tensor, seg1: torch.Tensor, seg2: torch.Tensor) -> dict[str, torch.Tensor]:
        x6 = torch.cat([norm_rgb, coarse, seg1, seg2], dim=1)
        f0 = self.relu(self.bn1(self.conv1(x6)))  # s2, 64
        f1 = self.layer1(self.maxpool(f0))  # s4, 256
        f2 = self.layer2(f1)  # s8, 512
        f3 = self.layer3(f2)  # s16, 1024
        f4 = self.layer4(f3)  # s32, 2048

        ppm = self.ppm(f4)
        h8, w8 = f2.shape[-2:]
        u8 = self.up_s8(
            torch.cat(
                [
                    F.interpolate(ppm, size=(h8, w8), mode='bilinear', align_corners=False),
                    F.interpolate(f3, size=(h8, w8), mode='bilinear', align_corners=False),
                    f2,
                ],
                dim=1,
            )
        )
        l8 = self.pred_s8(u8)
        p8 = torch.sigmoid(l8)

        h4, w4 = f1.shape[-2:]
        u4 = self.up_s4(
            torch.cat(
                [
                    F.interpolate(u8, size=(h4, w4), mode='bilinear', align_corners=False),
                    f1,
                    F.interpolate(p8, size=(h4, w4), mode='bilinear', align_corners=False),
                ],
                dim=1,
            )
        )
        l4 = self.pred_s4(u4)
        p4 = torch.sigmoid(l4)

        H, W = norm_rgb.shape[-2:]
        u1 = self.up_s1(
            torch.cat(
                [
                    F.interpolate(u4, size=(H, W), mode='bilinear', align_corners=False),
                    F.interpolate(f0, size=(H, W), mode='bilinear', align_corners=False),
                    x6,
                    F.interpolate(p4, size=(H, W), mode='bilinear', align_corners=False),
                ],
                dim=1,
            )
        )
        l1 = self.pred_s1(u1)
        return {'l8': l8, 'l4': l4, 'l1': l1}


class CascadePSPCorrector(nn.Module):
    """CascadePSP (CVPR 2020): 权重共享 2 步级联精修（Step1 粗调 -> Step2 细化）+ 多尺度梯度损失。"""

    def __init__(self, resnet50_ckpt: str | None = None):
        super().__init__()
        self.crm = _CascadeRefinementModule(resnet50_ckpt=resnet50_ckpt)
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def _run_cascade(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], tuple[int, int]]:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        # Step 1: seg1=coarse, seg2=coarse
        o1 = self.crm(norm_rgb, pri_p, pri_p, pri_p)
        p1_s8 = F.interpolate(torch.sigmoid(o1['l8']).detach(), size=pri_p.shape[-2:], mode='bilinear', align_corners=False)
        p1_s4 = F.interpolate(torch.sigmoid(o1['l4']).detach(), size=pri_p.shape[-2:], mode='bilinear', align_corners=False)
        # Step 2: 注入 Step1 粗细输出再精修
        o2 = self.crm(norm_rgb, pri_p, p1_s8, p1_s4)
        return o1, o2, hw

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        o1, o2, hw = self._run_cascade(rgb, prior)
        H, W = target.shape[-2:]
        m = (valid > 0.5).float()

        def _step_loss(o: dict[str, torch.Tensor]) -> torch.Tensor:
            l1 = _unpad(o['l1'], hw)
            l4 = _unpad(F.interpolate(o['l4'], size=o['l1'].shape[-2:], mode='bilinear', align_corners=False), hw)
            l8 = _unpad(F.interpolate(o['l8'], size=o['l1'].shape[-2:], mode='bilinear', align_corners=False), hw)
            prob1 = torch.sigmoid(l1.float())
            loss_l1 = ((prob1 - target.float()).abs() * m).sum() / m.sum().clamp_min(1.0)
            loss_g = _sobel_grad_l1(prob1, target.float(), m)
            return _bce_dice_loss(l1, target, valid) + 0.5 * _bce_dice_loss(l4, target, valid) + 0.25 * _bce_dice_loss(l8, target, valid) + 0.5 * loss_l1 + 2.0 * loss_g

        return 0.4 * _step_loss(o1) + 1.0 * _step_loss(o2)

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        _, o2, hw = self._run_cascade(rgb, prior)
        return torch.sigmoid(_unpad(o2['l1'], hw).float())


# =============================================================================
# 4. SOTA-3: SegRefiner (NeurIPS 2023) — 官方 DenoiseUNet 离散扩散 (~66.7M)
# =============================================================================


class SegRefiner3DSWrapper(nn.Module):
    """直接调用官方 SegRefiner DenoiseUNet（支持原生 512 & 1024 推理）。"""

    def __init__(self, segrefiner_repo: str, model_channels: int = 96, num_timesteps: int = 6):
        super().__init__()
        from train_segrefiner_bonai import OfficialSegRefinerModel

        self.core = OfficialSegRefinerModel(segrefiner_repo, model_channels=model_channels, num_timesteps=num_timesteps)

    def compute_loss(self, rgb: torch.Tensor, prior: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.core.forward_train(rgb, prior, target, valid)

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        prob = self.core.sample_denoise(rgb_p, pri_p)
        return _unpad(prob.float(), hw)


# =============================================================================
# 统一评估（含 raw direct 0.5 与 clean>=98% 校准阈值，三库原生尺寸）
# =============================================================================


def _apply_prob_rule(prior: torch.Tensor, prob: torch.Tensor, add_th: float, erase_th: float) -> torch.Tensor:
    is_fg = prior >= 0.5
    pred_add = (~is_fg) & (prob >= add_th)
    pred_keep = is_fg & (prob >= erase_th)
    return (pred_add | pred_keep).float()


@torch.no_grad()
def _collect_probs(model: nn.Module, loader, device: torch.device, precision: str) -> list[dict]:
    model.eval()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if (device.type == 'cuda' and precision == 'bfloat16') else nullcontext()
    cached = []
    for batch in loader:
        rgb = torch.as_tensor(batch['rgb'], device=device, dtype=torch.float32)
        ini = torch.as_tensor(batch['initial'], device=device, dtype=torch.float32)
        ref = torch.as_tensor(batch['reference'], dtype=torch.float32)
        val = torch.as_tensor(batch['valid'], dtype=torch.float32)
        modes = list(batch['mode'])
        with amp:
            prob = model.predict_prob(rgb, ini).detach().cpu()
        cached.append(
            {
                'prob': prob.to(torch.float16),
                'initial': ini.cpu().to(torch.float16),
                'reference': ref.to(torch.uint8),
                'valid': val.to(torch.uint8),
                'mode': modes,
            }
        )
    return cached


def _score_cached(cached: list[dict], add_th: float, erase_th: float) -> dict:
    from train_lite import _add_counts, _empty_counts, _summarize_totals, counts

    totals: dict[str, list[dict[str, int]]] = {}
    rgb_totals = _empty_counts()
    for item in cached:
        prob = item['prob'].float()
        ini = item['initial'].float()
        ref = item['reference'].float()
        val = item['valid'].float()
        pred = _apply_prob_rule(ini, prob, add_th, erase_th)
        for i, mode in enumerate(item['mode']):
            ini_np = (ini[i, 0] >= 0.5).numpy()
            pred_np = (pred[i, 0] >= 0.5).numpy()
            ref_np = (ref[i, 0] >= 0.5).numpy()
            val_np = (val[i, 0] > 0.5).numpy()
            slot = totals.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
            _add_counts(slot[0], counts(ini_np, ini_np, ref_np, val_np))
            _add_counts(slot[1], counts(ini_np, pred_np, ref_np, val_np))
            _add_counts(slot[2], counts(ini_np, pred_np, ref_np, val_np))
    return _summarize_totals(totals, rgb_totals)


def _calibrate_prob_thresholds(cached_calib: list[dict], clean_min: float = 0.983) -> tuple[dict[str, float], dict, bool]:
    best_rule = {'add_th': 0.5, 'erase_th': 0.5}
    best_res = _score_cached(cached_calib, 0.5, 0.5)
    best_pass = best_res['clean_iou'] >= clean_min
    best_key = (1 if best_pass else 0, best_res['final_corrupted_macro_iou'], best_res['clean_iou'])

    for add_th in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        for erase_th in (0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05):
            res = _score_cached(cached_calib, add_th, erase_th)
            ok = res['clean_iou'] >= clean_min
            key = (1 if ok else 0, res['final_corrupted_macro_iou'], res['clean_iou'])
            if key > best_key:
                best_key = key
                best_rule = {'add_th': add_th, 'erase_th': erase_th}
                best_res = res
                best_pass = ok
    return best_rule, best_res, best_pass


@torch.no_grad()
def _eval_rgb_only_bonai(model: nn.Module, loader, device: torch.device, precision: str) -> float:
    """将 prior 置零测试纯 RGB 预测 IoU（仅对 clean 样本统计去重后的全量 BONAI 图）。"""
    model.eval()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if (device.type == 'cuda' and precision == 'bfloat16') else nullcontext()
    tp = fp = fn = 0
    for batch in loader:
        modes = list(batch['mode'])
        keep = [i for i, m in enumerate(modes) if m == 'clean']
        if not keep:
            continue
        rgb = torch.as_tensor(batch['rgb'][keep], device=device, dtype=torch.float32)
        ref = torch.as_tensor(batch['reference'][keep], dtype=torch.float32)
        val = torch.as_tensor(batch['valid'][keep], dtype=torch.float32)
        zeros = torch.zeros((len(keep), 1, rgb.shape[-2], rgb.shape[-1]), device=device, dtype=torch.float32)
        with amp:
            prob = model.predict_prob(rgb, zeros).detach().cpu()
        p = (prob >= 0.5) & (val > 0.5)
        g = (ref >= 0.5) & (val > 0.5)
        tp += int((p & g).sum().item())
        fp += int((p & (~g)).sum().item())
        fn += int(((~p) & g).sum().item())
    return float(tp) / float(max(1, tp + fp + fn))


@torch.no_grad()
def _benchmark_latency_1024(model: nn.Module, device: torch.device, precision: str, warmup: int = 8, iters: int = 20) -> dict:
    model.eval()
    rgb = torch.rand((1, 3, 1024, 1024), device=device)
    pri = torch.zeros((1, 1, 1024, 1024), device=device)
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if (device.type == 'cuda' and precision == 'bfloat16') else nullcontext()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        with amp:
            _ = model.predict_prob(rgb, pri)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        with amp:
            _ = model.predict_prob(rgb, pri)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    vram = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == 'cuda' else 0.0
    return {
        'resolution': '1024x1024',
        'median_ms': round(float(np.median(times)), 2),
        'mean_ms': round(float(np.mean(times)), 2),
        'peak_vram_mib': round(float(vram), 1),
    }


def build_model(args) -> nn.Module:
    if args.model == 'raw_vmamba_t':
        return RawBackboneUNetCorrector('vmamba_t', pretrained_file=args.pretrained_file, vendor_dir=args.vendor_dir)
    if args.model == 'raw_overlock_t':
        return RawBackboneUNetCorrector('overlock_t', pretrained_file=args.pretrained_file, vendor_dir=args.vendor_dir)
    if args.model == 'sota_crm':
        return CRMCorrector(fpn_dim=128)
    if args.model == 'sota_cascadepsp':
        return CascadePSPCorrector(resnet50_ckpt=args.pretrained_file)
    if args.model == 'sota_segrefiner':
        return SegRefiner3DSWrapper(args.segrefiner_repo, model_channels=args.segrefiner_channels, num_timesteps=6)
    raise ValueError(f'Unknown model: {args.model}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Unified 3-Dataset Baseline & SOTA Benchmark')
    parser.add_argument('--model', choices=['raw_vmamba_t', 'raw_overlock_t', 'sota_crm', 'sota_cascadepsp', 'sota_segrefiner'], required=True)
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--multi-data-manifest', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pretrained-file', default=None)
    parser.add_argument('--vendor-dir', default=None)
    parser.add_argument('--segrefiner-repo', default='/home/sxzx409/roof_sota_bench_20261202/repos/SegRefiner')
    parser.add_argument('--segrefiner-channels', type=int, default=96)
    parser.add_argument('--batch-per-gpu', type=int, default=8)
    parser.add_argument('--grad-accum', type=int, default=2)
    parser.add_argument('--eval-batch-1024', type=int, default=2)
    parser.add_argument('--eval-batch-512', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1.5e-4)
    parser.add_argument('--max-epochs', type=int, default=60)
    parser.add_argument('--min-epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--clean-min-calib', type=float, default=0.983)
    parser.add_argument('--functional-test', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()

    from train_lite import (
        ImageMaskRoofEpisodes,
        _build_bonai_val_loader,
        _build_train_dataset,
        _make_loader,
        configure_runtime,
        corrupt_severe_fn,
        materialize_batch,
        prepare_partition,
        write_json,
    )

    work_root = configure_runtime(args.work_root)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(20261202)
    np.random.seed(20261202)

    settings = {
        'patch_size': 256 if args.functional_test else 512,
        'batch_per_gpu': 1 if args.functional_test else args.batch_per_gpu,
        'gradient_accumulation': 1 if args.functional_test else args.grad_accum,
        'workers_per_gpu': 0 if args.functional_test else 2,
        'precision': 'bfloat16',
        'train_crops_per_image': 1 if args.functional_test else 2,
        'validation_crops_per_image': 1,
        'seed': 20261202,
        'validation_seed': 20261202 + 777,
        'calibration_fraction': 0.5,
        'calibration_seed': 20261104,
        'release_current_below': 0.5,
        'release_candidate_threshold': 0.85,
    }
    excluded_groups = ['L18_107040_219552']
    train_cfg = {
        'seed': 20261202,
        'patch_size': settings['patch_size'],
        'train_crops_per_image': settings['train_crops_per_image'],
        'whu_train_per_epoch': 1600,
        'inria_train_per_epoch': 1600,
        'mild85_train_clean_ratio': 0.25,
        'clean_every': 4,
        'excluded_groups': excluded_groups,
    }
    _, partition = prepare_partition(args.cache, settings, functional_only=args.functional_test, verify=False)
    multi_manifest = json.loads(Path(args.multi_data_manifest).read_text(encoding='utf-8'))

    run_dir = work_root / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(args).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'>>> [{args.run_name}] model={args.model} params={total_params/1e6:.2f}M device={device}', flush=True)

    # 校准集快速验证（每轮 512 裁片做早停选模，与 r6/p6 严格一致）
    val512_settings = dict(settings, patch_size=256 if args.functional_test else 512, batch_per_gpu=1 if args.functional_test else args.eval_batch_512)
    calib_512 = _build_bonai_val_loader(args.cache, val512_settings, partition['calibration_groups'], excluded_groups, 'mild85')
    if args.functional_test:
        calib_512.dataset.indices = calib_512.dataset.indices[:5]

    max_ep = 2 if args.functional_test else args.max_epochs
    min_ep = 1 if args.functional_test else args.min_epochs
    patience = args.patience

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    est_n = 2 if args.functional_test else 8024
    steps_per_ep = max(1, est_n // (settings['batch_per_gpu'] * settings['gradient_accumulation']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, min(max_ep, 30) * steps_per_ep), eta_min=args.lr * 0.05)
    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()

    best_score = -1.0
    best_ep = 0
    no_improve = 0
    best_path = run_dir / 'best.pt'
    hist_path = run_dir / 'history.jsonl'

    for epoch in ([] if (args.eval_only and best_path.exists()) else range(1, max_ep + 1)):
        t0 = time.time()
        train_ds = _build_train_dataset(
            args.cache,
            train_cfg,
            settings,
            epoch - 1,
            return_center_target=False,
            multi_manifest=multi_manifest,
            functional_test=args.functional_test,
            input_mode='mild85',
        )
        if args.functional_test:
            train_ds = torch.utils.data.Subset(train_ds, list(range(min(4, len(train_ds)))))
        while True:
            cur_bs = int(settings['batch_per_gpu'])
            ga = int(settings['gradient_accumulation'])
            loader = _make_loader(train_ds, cur_bs, settings['workers_per_gpu'], shuffle=True)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            n_batches = 0
            oom_hit = False
            try:
                for step_idx, batch in enumerate(loader, start=1):
                    batch = materialize_batch(batch, pin_memory=(device.type == 'cuda'))
                    rgb = batch['rgb'].to(device, non_blocking=True)
                    ini = batch['initial'].to(device, non_blocking=True)
                    ref = batch['reference'].to(device, non_blocking=True)
                    val = batch['valid'].to(device, non_blocking=True)
                    with amp_ctx:
                        loss = model.compute_loss(rgb, ini, ref, val)
                    (loss / ga).backward()
                    loss_sum += float(loss.detach().item())
                    n_batches += 1
                    if step_idx % ga == 0 or step_idx == len(loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
            except RuntimeError as exc:
                if 'out of memory' in str(exc).lower() and cur_bs > 2:
                    oom_hit = True
                    new_bs = max(2, cur_bs // 2)
                    new_ga = max(1, (cur_bs * ga) // new_bs)
                    print(f'[OOM-FALLBACK] {args.run_name} ep={epoch}: batch {cur_bs}x{ga} -> {new_bs}x{new_ga}', flush=True)
                    rgb = ini = ref = val = loss = None
                    optimizer.zero_grad(set_to_none=True)
                    del loader
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                    settings['batch_per_gpu'] = new_bs
                    settings['gradient_accumulation'] = new_ga
                else:
                    raise
            if not oom_hit:
                break

        cached_v = _collect_probs(model, calib_512, device, 'bfloat16')
        vm = _score_cached(cached_v, 0.5, 0.5)
        cor_v = vm['final_corrupted_macro_iou']
        cln_v = vm['clean_iou']
        score = 0.75 * cor_v + 0.25 * cln_v
        if cln_v < 0.975:
            score -= (0.975 - cln_v) * 0.5
        dt = time.time() - t0
        rec = {
            'epoch': epoch,
            'loss': loss_sum / max(1, n_batches),
            'val_corrupted_iou': cor_v,
            'val_clean_iou': cln_v,
            'score': score,
            'seconds': round(dt, 1),
        }
        with hist_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print(
            f'[{args.run_name} ep {epoch}/{max_ep}] n={len(train_ds)} loss={rec["loss"]:.4f} '
            f'cor={cor_v*100:.2f}% clean={cln_v*100:.2f}% score={score:.4f} ({dt:.1f}s)',
            flush=True,
        )

        if score > best_score + 1e-4:
            best_score = score
            best_ep = epoch
            no_improve = 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'score': score}, best_path)
        else:
            no_improve += 1
            if epoch >= min_ep and no_improve >= patience:
                print(f'>>> [{args.run_name}] Early stopped at ep {epoch} (best ep={best_ep}, score={best_score:.4f})', flush=True)
                break

    # 载入最佳权重进行三库原生生态独立审核
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=False)['model'], strict=True)

    eval_sz = 256 if args.functional_test else 1024
    eval_bs = 1 if args.functional_test else args.eval_batch_1024
    nat_settings = dict(settings, patch_size=eval_sz, batch_per_gpu=eval_bs, workers_per_gpu=0)
    calib_1024 = _build_bonai_val_loader(args.cache, nat_settings, partition['calibration_groups'], excluded_groups, 'mild85')
    audit_1024 = _build_bonai_val_loader(args.cache, nat_settings, partition['audit_groups'], excluded_groups, 'mild85')
    if args.functional_test:
        calib_1024.dataset.indices = calib_1024.dataset.indices[:5]
        audit_1024.dataset.indices = audit_1024.dataset.indices[:5]

    c_calib = _collect_probs(model, calib_1024, device, 'bfloat16')
    best_rule, calib_cal, clean_pass = _calibrate_prob_thresholds(c_calib, clean_min=args.clean_min_calib)
    calib_raw = _score_cached(c_calib, 0.5, 0.5)

    c_audit = _collect_probs(model, audit_1024, device, 'bfloat16')
    audit_raw = _score_cached(c_audit, 0.5, 0.5)
    audit_cal = _score_cached(c_audit, best_rule['add_th'], best_rule['erase_th'])
    rgb_only_bonai = _eval_rgb_only_bonai(model, audit_1024, device, 'bfloat16')

    # WHU 原生 512 & Inria 原生 1024
    ext_reports = {}
    for ds_key, manifest_key, seed_off, bs in (
        ('whu_512', 'whu_val', 301, 1 if args.functional_test else args.eval_batch_512),
        ('inria_1024', 'inria_val', 401, 1 if args.functional_test else args.eval_batch_1024),
    ):
        items = (multi_manifest.get(manifest_key) or [])[:2] if args.functional_test else (multi_manifest.get(manifest_key) or [])
        if not items:
            continue
        ds = ImageMaskRoofEpisodes(
            items=items,
            corrupt_severe_fn=corrupt_severe_fn,
            seed=20261202 + seed_off,
            training=False,
            severity='mild85',
            include_clean=True,
        )
        ld = _make_loader(ds, batch_size=bs, workers=0, shuffle=False)
        c_ext = _collect_probs(model, ld, device, 'bfloat16')
        ext_reports[f'audit_{ds_key}_mild85_direct'] = _score_cached(c_ext, 0.5, 0.5)
        ext_reports[f'audit_{ds_key}_mild85_calibrated'] = _score_cached(c_ext, best_rule['add_th'], best_rule['erase_th'])

    latency = _benchmark_latency_1024(model, device, 'bfloat16', warmup=2 if args.functional_test else 8, iters=3 if args.functional_test else 20)

    def _macro3(key_b: dict, key_w: dict, key_i: dict) -> dict:
        if not key_w or not key_i:
            return None
        init_m = (key_b['initial_corrupted_macro_iou'] + key_w['initial_corrupted_macro_iou'] + key_i['initial_corrupted_macro_iou']) / 3.0
        fin_m = (key_b['final_corrupted_macro_iou'] + key_w['final_corrupted_macro_iou'] + key_i['final_corrupted_macro_iou']) / 3.0
        cln_m = (key_b['clean_iou'] + key_w['clean_iou'] + key_i['clean_iou']) / 3.0
        return {
            'mild85_init_macro_iou': round(init_m, 6),
            'mild85_final_macro_iou': round(fin_m, 6),
            'mild85_gain_pp': round((fin_m - init_m) * 100.0, 4),
            'clean_macro_iou': round(cln_m, 6),
        }

    report = {
        'run_name': args.run_name,
        'model_type': args.model,
        'total_parameters': total_params,
        'best_epoch': best_ep,
        'protocol': {
            'datasets': 'BONAI(1024) + WHU(512) + Inria(1024)',
            'input_mode': 'mild85 (~75.6% macro)',
            'min_epochs': min_ep,
            'patience': patience,
            'max_epochs': max_ep,
            'clean_min_calib': args.clean_min_calib,
            'zero_distillation': True,
            'zero_teacher': True,
        },
        'latency_1024_bf16': latency,
        'bonai_1024_rgb_only_zero_prior_iou': round(rgb_only_bonai, 6),
        'clean_threshold_met_on_calib': clean_pass,
        'selected_prob_rule': best_rule,
        'calibrate_1024_mild85_direct': calib_raw,
        'calibrate_1024_mild85_calibrated': calib_cal,
        'audit_1024_mild85_direct': audit_raw,
        'audit_1024_mild85_calibrated': audit_cal,
        **ext_reports,
        'summary_3datasets_direct': _macro3(audit_raw, ext_reports.get('audit_whu_512_mild85_direct'), ext_reports.get('audit_inria_1024_mild85_direct')),
        'summary_3datasets_calibrated': _macro3(audit_cal, ext_reports.get('audit_whu_512_mild85_calibrated'), ext_reports.get('audit_inria_1024_mild85_calibrated')),
    }
    write_json(run_dir / 'final_report.json', report)
    print(
        f'>>> [DONE {args.run_name}] params={total_params/1e6:.2f}M best_ep={best_ep} '
        f'BONAI_direct={audit_raw["final_corrupted_macro_iou"]*100:.2f}%(cln={audit_raw["clean_iou"]*100:.2f}%) '
        f'BONAI_cal={audit_cal["final_corrupted_macro_iou"]*100:.2f}%(cln={audit_cal["clean_iou"]*100:.2f}%) '
        f'| 3DS_cal={(report.get("summary_3datasets_calibrated") or {}).get("mild85_final_macro_iou", 0.0)*100:.2f}% '
        f'(WHU={(ext_reports.get("audit_whu_512_mild85_calibrated") or {}).get("final_corrupted_macro_iou", 0.0)*100:.2f}%, '
        f'Inria={(ext_reports.get("audit_inria_1024_mild85_calibrated") or {}).get("final_corrupted_macro_iou", 0.0)*100:.2f}%)',
        flush=True,
    )


if __name__ == '__main__':
    main()
