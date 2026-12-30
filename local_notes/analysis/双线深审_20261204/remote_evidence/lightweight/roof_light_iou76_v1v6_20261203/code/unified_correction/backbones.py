"""2025-2026 非大模型强视觉骨干适配层（OverLoCK-T / VMamba-T）与纯 PyTorch 通用 U-Net 解码器。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F


def _gn(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None and skip.shape[1] > 0:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
        return self.conv(x)


class GenericUNetDecoder(nn.Module):
    """与 SMP U-Net 等效的五级跳接解码器 (256, 128, 64, 32, 16)，纯 PyTorch 无外部依赖。"""

    def __init__(
        self,
        encoder_channels: list[int],
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
    ):
        super().__init__()
        # encoder_channels = [3, c1(s2), c2(s4), c3(s8), c4(s16), c5(s32)]
        skips = [encoder_channels[4], encoder_channels[3], encoder_channels[2], encoder_channels[1], 0]
        in_chs = [encoder_channels[5], *decoder_channels[:-1]]
        self.blocks = nn.ModuleList([
            _DecoderBlock(ic, sc, oc)
            for ic, sc, oc in zip(in_chs, skips, decoder_channels)
        ])

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        # features: [raw(s1), f1(s2), f2(s4), f3(s8), f4(s16), f5(s32)]
        x = features[5]
        skips = [features[4], features[3], features[2], features[1], None]
        for blk, skip in zip(self.blocks, skips):
            x = blk(x, skip)
        if x.shape[-2:] != features[0].shape[-2:]:
            x = F.interpolate(x, size=features[0].shape[-2:], mode='bilinear', align_corners=False)
        return x


class OverLoCKTEncoder(nn.Module):
    """CVPR 2025 Oral OverLoCK-T 纯 ConvNet 动态大核骨干，输出标准 6 元组 [raw, empty, s4, s8, s16, s32]。"""

    out_channels = [3, 0, 64, 128, 256, 640]

    def __init__(self, vendor_dir: str | None = None, pretrained_file: str | None = None):
        super().__init__()
        vdir = vendor_dir or os.environ.get('OVERLOCK_VENDOR_DIR', '')
        if vdir and vdir not in sys.path:
            sys.path.insert(0, vdir)
        from models.overlock import overlock_t
        self.net = overlock_t(pretrained=False)
        if pretrained_file:
            ckpt = torch.load(pretrained_file, map_location='cpu')
            sd = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
            self.net.load_state_dict(sd, strict=False)
        # 释放分类头以节省显存和避免 DDP 未使用参数
        for attr in ('head', 'aux_head'):
            if hasattr(self.net, attr):
                setattr(self.net, attr, nn.Identity())

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, _, h, w = x.shape
        empty_s2 = x.new_empty((b, 0, h // 2, w // 2))

        # Base-Net: stage 1 (stride 4, 64ch) & stage 2 (stride 8, 128ch)
        f1 = self.net.patch_embed1(x)
        for blk in self.net.blocks1:
            f1 = blk(f1)

        f2 = self.net.patch_embed2(f1)
        for blk in self.net.blocks2:
            f2 = blk(f2)

        # Overview-Net: 生成全局自顶向下语义上下文 ctx
        x3 = self.net.patch_embed3(f2)
        for blk in self.net.blocks3:
            x3 = blk(x3)

        ctx = self.net.patch_embed4(x3)
        for blk in self.net.blocks4:
            ctx = blk(ctx)

        # Focus-Net: 以 Overview 上下文引导 stage 3 (stride 16, 256ch) & stage 4 (stride 32, 640ch)
        ctx_ori = self.net.high_level_proj(ctx)
        ctx_up = F.interpolate(ctx_ori, size=x3.shape[2:], mode='bilinear', align_corners=False)
        f3 = x3
        c_cur = ctx_up
        for idx, blk in enumerate(self.net.sub_blocks3):
            if idx == 0:
                c_cur = ctx_up
            f3, c_cur = blk(f3, c_cur, ctx_up)

        f4, c_cur = self.net.patch_embedx(f3, c_cur)
        for blk in self.net.sub_blocks4:
            f4, c_cur = blk(f4, c_cur, ctx_ori)

        return [x, empty_s2, f1, f2, f3, f4]


class VMambaTEncoder(nn.Module):
    """VMamba-T (s1l8) 视觉状态空间骨干，输出标准 6 元组 [raw, empty, s4, s8, s16, s32]。"""

    out_channels = [3, 0, 96, 192, 384, 768]

    def __init__(self, vendor_dir: str | None = None, pretrained_file: str | None = None):
        super().__init__()
        vdir = vendor_dir or os.environ.get('VMAMBA_VENDOR_DIR', '')
        if vdir and vdir not in sys.path:
            sys.path.insert(0, vdir)
        from vmamba import Backbone_VSSM
        self.net = Backbone_VSSM(
            out_indices=(0, 1, 2, 3),
            dims=96,
            depths=(2, 2, 8, 2),
            ssm_d_state=1,
            ssm_dt_rank='auto',
            ssm_ratio=1.0,
            ssm_conv=3,
            ssm_conv_bias=False,
            forward_type='v05_noz',
            mlp_ratio=4.0,
            downsample_version='v3',
            patchembed_version='v2',
            drop_path_rate=0.2,
            norm_layer='ln2d',
            pretrained=None,
        )
        if pretrained_file:
            ckpt = torch.load(pretrained_file, map_location='cpu')
            sd = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
            inc = self.net.load_state_dict(sd, strict=False)
            if any(not k.startswith('outnorm') for k in inc.missing_keys):
                raise RuntimeError(f'VMamba-T 权重加载异常缺失: {inc.missing_keys[:5]}')

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, _, h, w = x.shape
        empty_s2 = x.new_empty((b, 0, h // 2, w // 2))
        f1, f2, f3, f4 = self.net(x)
        return [x, empty_s2, f1, f2, f3, f4]


def build_encoder_and_decoder(
    encoder_name: str,
    imagenet_file: str | None = None,
    vendor_dir: str | None = None,
) -> tuple[nn.Module, nn.Module, list[int]]:
    if encoder_name == 'overlock_t':
        enc = OverLoCKTEncoder(vendor_dir=vendor_dir, pretrained_file=imagenet_file)
        dec = GenericUNetDecoder(enc.out_channels, decoder_channels=(256, 128, 64, 32, 16))
        return enc, dec, list(enc.out_channels)
    if encoder_name == 'vmamba_t':
        enc = VMambaTEncoder(vendor_dir=vendor_dir, pretrained_file=imagenet_file)
        dec = GenericUNetDecoder(enc.out_channels, decoder_channels=(256, 128, 64, 32, 16))
        return enc, dec, list(enc.out_channels)

    # 兼容原有 SMP 骨干 (resnet18 / resnet50 / mit_b2)
    import segmentation_models_pytorch as smp
    from .model import replace_batchnorm_with_groupnorm, _load_encoder_weights
    base_unet = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        decoder_channels=(256, 128, 64, 32, 16),
        decoder_use_norm='batchnorm',
        activation=None,
    )
    replace_batchnorm_with_groupnorm(base_unet.decoder)
    if imagenet_file:
        _load_encoder_weights(base_unet.encoder, imagenet_file)
    return base_unet.encoder, base_unet.decoder, list(base_unet.encoder.out_channels)
