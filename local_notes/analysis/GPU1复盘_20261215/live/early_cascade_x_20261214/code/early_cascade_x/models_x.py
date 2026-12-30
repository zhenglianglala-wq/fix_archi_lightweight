"""新一代跨思维轻量化纠错实验矩阵（X1–X4，全系严格 < 20.0M、零蒸馏零教师、严格原生 1024 与 512）。

设计直接综合三大实证支柱：
1. 精度线 S0 (`88.11%` BONAI 1024 / `92.97%` 3DS / `rgb_roof_logits` 单头 `+11.33 pp`):
   - Early-Prior 标注前置主干（从 Layer 1 注入 `[prior, dist_prior]`，让 100% 主干容量同时看见影像与先验）
   - 原生 `s2` 浅层边缘旁路 (`ShallowDetailStem`)
   - 训练期零推理开销 BONAI 3D 视差显式解耦（`offset + facade + footprint + scene_tilt`，推理期完全跳过）
2. SOTA (`CascadePSP ep34 = 85.74%` 仍在攀升 / `CRM 8.56M 零预训练 = 83.56%`):
   - 权重共享 2 步级联精修（2× 有效深度、零额外参数）
   - CRM 连续坐标对齐 (`CAM`) + 原分辨率隐式 MLP
   - 纯粹聚焦多尺度直接重建损失 (`BCE + Dice + 0.5*L1 + 2.0*SobelGrad`)，彻底取消污染性的 Stage-0 纯 RGB 预热与僵硬残差门控
3. 轻量化跨领域创新（3 种独立预训练主干 × 4 种互补范式）:
   - X1 (`x1_early_cascade_crm_hrnet18`, ~13M): HRNet-W18 (W32 切片) + 7ch 前置 + s2 边缘 + 2 步级联 + CAM 隐式对齐 + S0 3D
   - X2 (`x2_deq_error_feedback_mamba`, ~16.5M): 控制论/DEQ 误差创新与不确定性熵闭环反馈 + 早融合 Lite-VMamba-T (推理 3 步不动点)
   - X3 (`x3_flow_morph_cascade_hrnet18`, ~14M): 视频光流/医学配准范式 — 多尺度 4D 相关体自监督刚性位移配准 → 2 步级联精修（专攻 SHIFT）
   - X4 (`x4_spectral_ffc_cond_peel_r50lite`, ~13.5M): 信号处理 2D FFT 全局频谱混合 (LaMa FFC) + 先验条件化三层软背景剥离 + ResNet50-0.625x 级联
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
for _p in (str(_CODE_ROOT), str(_CODE_ROOT / 'light_correction')):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# =============================================================================
# 通用工具函数（严格原生 1024/512、BF16 安全、零 CPU 瓶颈）
# =============================================================================


def _gn(c: int) -> nn.GroupNorm:
    g = min(8, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


def pad_to_32(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph == 0 and pw == 0:
        return x, (h, w)
    return F.pad(x, (0, pw, 0, ph), mode='reflect'), (h, w)


def unpad_hw(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    return x[..., : hw[0], : hw[1]]


def compute_fast_dist_field_gpu(mask: torch.Tensor) -> torch.Tensor:
    """全 GPU 向量化多尺度平滑有符号距离场 [-1, 1]（零 CPU EDT 开销，严格兼容 512/1024）。"""
    m = (mask.float() >= 0.5).float()
    # 多半径平滑近似：前景内部趋近 +1、背景外部趋近 -1、边界 ±16px 连续过渡
    d1 = F.avg_pool2d(m, kernel_size=3, stride=1, padding=1)
    d2 = F.avg_pool2d(m, kernel_size=7, stride=1, padding=3)
    d3 = F.avg_pool2d(m, kernel_size=15, stride=1, padding=7)
    d4 = F.avg_pool2d(m, kernel_size=31, stride=1, padding=15)
    signed = (0.35 * d1 + 0.30 * d2 + 0.20 * d3 + 0.15 * d4) * 2.0 - 1.0
    return signed.to(mask.dtype)


def compute_rgb_grad_mag(rgb: torch.Tensor) -> torch.Tensor:
    """全 GPU 1 通道 Sobel 边缘强度图（辅助高频屋顶边缘对齐）。"""
    g = rgb.float().mean(dim=1, keepdim=True)
    gx = F.pad(g[:, :, :, 1:] - g[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(g[:, :, 1:, :] - g[:, :, :-1, :], (0, 0, 0, 1))
    mag = torch.sqrt(gx * gx + gy * gy + 1e-6).clamp(0.0, 1.0)
    return mag.to(rgb.dtype)


def warp_with_pixel_flow(x: torch.Tensor, flow_px: torch.Tensor) -> torch.Tensor:
    """BF16 安全的像素位移场双线性重采样（flow_px 单位为当前图像素）。"""
    _, _, h, w = x.shape
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        fl = flow_px.float()
        if fl.shape[-2:] != (h, w):
            sx = float(w) / float(max(fl.shape[-1], 1))
            sy = float(h) / float(max(fl.shape[-2], 1))
            fl = F.interpolate(fl, size=(h, w), mode='bilinear', align_corners=False)
            fl = torch.stack([fl[:, 0] * sx, fl[:, 1] * sy], dim=1)
        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=torch.float32)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        nx = gx.unsqueeze(0) - fl[:, 0] * (2.0 / max(w - 1, 1))
        ny = gy.unsqueeze(0) - fl[:, 1] * (2.0 / max(h - 1, 1))
        out = F.grid_sample(
            x.float(),
            torch.stack([nx, ny], dim=-1),
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        )
    return out.to(x.dtype)


# =============================================================================
# 共享轻量核心积木（S0 s2 边缘旁路 + S0 训练期 3D 解耦头 + CRM CAM 隐式细化头）
# =============================================================================


class ShallowEdgeStemS2(nn.Module):
    """继承自精度线 S0 的 stride-2 浅层高分边缘旁路，同时接收归一化 RGB 与先验/反馈通道。"""

    def __init__(self, in_ch: int, out_ch: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TrainOnly3DParallaxHead(nn.Module):
    """S0 风格训练期 BONAI 3D 视差显式解耦辅助头（仅训练期监督，推理期零计算开销）。"""

    def __init__(self, in_ch: int = 96):
        super().__init__()
        self.offset_head = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 2, 1),
        )
        self.facade_head = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 1, 1),
        )
        self.footprint_head = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 1, 1),
        )
        self.tilt_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(in_ch, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 2),
        )

    def forward(self, feat_s4: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            'offset_s4': self.offset_head(feat_s4),
            'facade_logits_s4': self.facade_head(feat_s4),
            'footprint_logits_s4': self.footprint_head(feat_s4),
            'scene_tilt': F.normalize(self.tilt_head(feat_s4).float(), dim=1, eps=1e-6),
        }


class MultiScaleCascadeCAMDecoder(nn.Module):
    """统一多尺度 FPN + CRM 连续坐标对齐 (CAM) + 原分辨率隐式 MLP 细化解码器。

    直接预测 l8 / l4 / l1 三尺度 logits（彻底摒弃僵硬的 logit(prior)+gate*delta 枷锁）。
    """

    def __init__(self, stage_channels: tuple[int, int, int, int], s2_ch: int = 32, raw_ch: int = 7, fpn_dim: int = 96, use_cam: bool = True):
        super().__init__()
        c4, c8, c16, c32 = stage_channels
        self.use_cam = bool(use_cam)
        self.lat32 = nn.Sequential(nn.Conv2d(c32, fpn_dim, 1, bias=False), _gn(fpn_dim), nn.SiLU(inplace=True))
        self.lat16 = nn.Sequential(nn.Conv2d(c16, fpn_dim, 1, bias=False), _gn(fpn_dim), nn.SiLU(inplace=True))
        self.lat8 = nn.Sequential(nn.Conv2d(c8, fpn_dim, 1, bias=False), _gn(fpn_dim), nn.SiLU(inplace=True))
        self.lat4 = nn.Sequential(nn.Conv2d(c4, fpn_dim, 1, bias=False), _gn(fpn_dim), nn.SiLU(inplace=True))

        self.smooth8 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), _gn(fpn_dim), nn.SiLU(inplace=True))
        self.pred_s8 = nn.Conv2d(fpn_dim, 1, 1)

        self.smooth4 = nn.Sequential(
            nn.Conv2d(fpn_dim + 1, fpn_dim, 3, padding=1, bias=False),
            _gn(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.pred_s4 = nn.Conv2d(fpn_dim, 1, 1)

        if self.use_cam:
            self.cam_offset = nn.Sequential(
                nn.Conv2d(fpn_dim + raw_ch, 48, 3, padding=1, bias=False),
                _gn(48),
                nn.SiLU(inplace=True),
                nn.Conv2d(48, 2, 1),
            )
            nn.init.zeros_(self.cam_offset[-1].weight)
            nn.init.zeros_(self.cam_offset[-1].bias)

        # s2 浅层融合（降低 s1 显存同时保留 1–2px 清晰屋顶锐边）
        self.s2_fuse = nn.Sequential(
            nn.Conv2d(fpn_dim + s2_ch + 1, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
        )
        # 原分辨率 s1 隐式 MLP（1x1 卷积，1024x1024 显存极轻且像素级锐利）
        mlp_in = 48 + raw_ch + 1 + (2 if self.use_cam else 0)
        self.s1_mlp = nn.Sequential(
            nn.Conv2d(mlp_in, 48, 1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(
        self,
        feats: list[torch.Tensor],
        s2_feat: torch.Tensor,
        raw_in: torch.Tensor,
        extra_s4_mod: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        f4, f8, f16, f32 = feats
        p32 = self.lat32(f32)
        p16 = self.lat16(f16) + F.interpolate(p32, size=f16.shape[-2:], mode='bilinear', align_corners=False)
        p8 = self.smooth8(self.lat8(f8) + F.interpolate(p16, size=f8.shape[-2:], mode='bilinear', align_corners=False))
        l8 = self.pred_s8(p8)
        prob8_up = F.interpolate(torch.sigmoid(l8), size=f4.shape[-2:], mode='bilinear', align_corners=False)

        p4_in = self.lat4(f4) + F.interpolate(p8, size=f4.shape[-2:], mode='bilinear', align_corners=False)
        if extra_s4_mod is not None:
            p4_in = p4_in * extra_s4_mod
        p4 = self.smooth4(torch.cat([p4_in, prob8_up], dim=1))
        l4 = self.pred_s4(p4)
        prob4 = torch.sigmoid(l4)

        H, W = raw_in.shape[-2:]
        h2, w2 = s2_feat.shape[-2:]
        if self.use_cam:
            raw_s4 = F.interpolate(raw_in, size=p4.shape[-2:], mode='bilinear', align_corners=False)
            delta_xy = torch.tanh(self.cam_offset(torch.cat([p4, raw_s4], dim=1)).float()) * 0.05
            with torch.amp.autocast(device_type=raw_in.device.type, enabled=False):
                d_s2 = F.interpolate(delta_xy, size=(h2, w2), mode='bilinear', align_corners=False)
                yy = torch.linspace(-1.0, 1.0, h2, device=raw_in.device, dtype=torch.float32)
                xx = torch.linspace(-1.0, 1.0, w2, device=raw_in.device, dtype=torch.float32)
                gy, gx = torch.meshgrid(yy, xx, indexing='ij')
                grid = torch.stack([gx.unsqueeze(0) + d_s2[:, 0], gy.unsqueeze(0) + d_s2[:, 1]], dim=-1).clamp(-1.0, 1.0)
                p4_aligned = F.grid_sample(p4.float(), grid, mode='bilinear', padding_mode='border', align_corners=False).to(p4.dtype)
            d_s1 = F.interpolate(delta_xy, size=(H, W), mode='bilinear', align_corners=False).to(raw_in.dtype)
        else:
            p4_aligned = F.interpolate(p4, size=(h2, w2), mode='bilinear', align_corners=False)
            d_s1 = None

        prob4_s2 = F.interpolate(prob4, size=(h2, w2), mode='bilinear', align_corners=False)
        f_s2 = self.s2_fuse(torch.cat([p4_aligned, s2_feat, prob4_s2], dim=1))
        f_s1 = F.interpolate(f_s2, size=(H, W), mode='bilinear', align_corners=False)
        prob4_s1 = F.interpolate(prob4, size=(H, W), mode='bilinear', align_corners=False)
        parts = [f_s1, raw_in, prob4_s1]
        if d_s1 is not None:
            parts.append(d_s1)
        l1 = self.s1_mlp(torch.cat(parts, dim=1))
        return {'l8': l8, 'l4': l4, 'l1': l1, 'p4_feat': p4}


# =============================================================================
# 主干家族 #1: Early-Prior HRNet-W18 (10.95M，离线 hrnetv2_w32 精确切片热启动)
# =============================================================================


class _FallbackEarlyHRNet(nn.Module):
    """仅本地无 timm 时的轻量替身（工作站 sxzx 已核验 timm 1.0.22，正式训练 100% 走 timm hrnet_w18）。"""

    out_channels = (128, 256, 512, 1024)

    def __init__(self, in_ch: int = 7):
        super().__init__()
        self.s4 = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, stride=2, padding=1, bias=False), _gn(64), nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), _gn(128), nn.SiLU(inplace=True),
        )
        self.s8 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), _gn(256), nn.SiLU(inplace=True))
        self.s16 = nn.Sequential(nn.Conv2d(256, 512, 3, stride=2, padding=1, bias=False), _gn(512), nn.SiLU(inplace=True))
        self.s32 = nn.Sequential(nn.Conv2d(512, 1024, 3, stride=2, padding=1, bias=False), _gn(1024), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f4 = self.s4(x)
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        f32 = self.s32(f16)
        return [f4, f8, f16, f32]


class EarlyPriorHRNetW18(nn.Module):
    """标注前置 HRNet-W18：将 conv1 扩为 in_ch（RGB 3ch 精确继承离线 W32 权重，其余通道零初始化）。"""

    def __init__(self, in_ch: int = 7, pretrained_w32_file: str | None = None):
        super().__init__()
        self.in_ch = int(in_ch)
        self.backend_info = 'fallback'
        try:
            import timm

            net = timm.create_model('hrnet_w18', pretrained=False, features_only=True, out_indices=(1, 2, 3, 4))
            # 先按标准 3ch 切片加载离线 hrnetv2_w32 权重
            loaded_info = 'scratch'
            if pretrained_w32_file and Path(pretrained_w32_file).exists():
                loaded_info = self._load_w32_sliced(net, pretrained_w32_file)
            # 再扩展 conv1: 3ch -> in_ch（RGB 通道保留预训练权重，先验/级联通道零初始化）
            old_c1 = net.conv1
            new_c1 = nn.Conv2d(
                self.in_ch,
                old_c1.out_channels,
                kernel_size=old_c1.kernel_size,
                stride=old_c1.stride,
                padding=old_c1.padding,
                bias=(old_c1.bias is not None),
            )
            with torch.no_grad():
                new_c1.weight.zero_()
                new_c1.weight[:, :3].copy_(old_c1.weight)
                if old_c1.bias is not None and new_c1.bias is not None:
                    new_c1.bias.copy_(old_c1.bias)
            net.conv1 = new_c1
            self.net = net
            self.out_channels = tuple(net.feature_info.channels())  # (128, 256, 512, 1024)
            self.backend_info = f'timm_hrnet_w18_early{in_ch}ch({loaded_info})'
        except Exception as exc:
            self.net = _FallbackEarlyHRNet(in_ch=in_ch)
            self.out_channels = self.net.out_channels
            self.backend_info = f'fallback_early{in_ch}ch({type(exc).__name__})'

    @staticmethod
    def _load_w32_sliced(net: nn.Module, ckpt_path: str) -> str:
        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = raw['state_dict'] if isinstance(raw, dict) and 'state_dict' in raw else raw
        tgt = net.state_dict()
        matched, exact = 0, 0
        new_sd = {}
        for k, v in tgt.items():
            src = sd.get(k, sd.get('module.' + k))
            if src is None or src.ndim != v.ndim:
                continue
            if tuple(src.shape) == tuple(v.shape):
                new_sd[k] = src
                exact += 1
                matched += 1
            elif all(s >= t for s, t in zip(src.shape, v.shape)):
                slices = tuple(slice(0, t) for t in v.shape)
                new_sd[k] = src[slices].contiguous()
                matched += 1
        net.load_state_dict(new_sd, strict=False)
        return f'w32_sliced:{matched}/{len(tgt)},exact:{exact}'

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return list(self.net(x))


# =============================================================================
# 主干家族 #2: Early-Prior Lite-VMamba-T (14.5M，官方 vssm1_tiny 精确切片 + 零初始化 s2 前置)
# =============================================================================


class EarlyPriorLiteVMambaT(nn.Module):
    """标注/控制反馈前置 Lite-VMamba-T：在 stem_s2 (48ch) 注入零初始化多通道控制信号，100% 继承官方预训练权重。"""

    out_channels = (96, 192, 384, 768)

    def __init__(self, extra_ch: int = 6, pretrained_file: str | None = None, vendor_dir: str | None = None):
        super().__init__()
        from light_correction.lite_vmamba import LiteVMambaTEncoder

        self.base = LiteVMambaTEncoder(pretrained_file=pretrained_file, vendor_dir=vendor_dir)
        self.extra_s2_stem = nn.Conv2d(extra_ch, 48, kernel_size=3, stride=2, padding=1, bias=False)
        nn.init.zeros_(self.extra_s2_stem.weight)
        self.backend_info = f'early_lite_vmamba_t(extra={extra_ch},pre={bool(pretrained_file)})'

    def forward(self, norm_rgb: torch.Tensor, extra_full: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # 复刻 LiteVMambaTEncoder.forward 并在 s2 层注入零初始化先验/反馈信号
        s2 = self.base.stem_s2(norm_rgb) + self.extra_s2_stem(extra_full.to(norm_rgb.dtype))
        x = self.base.stem_s4(s2)
        outs: list[torch.Tensor] = []
        for s_idx, (blocks, ds, on) in enumerate(zip(self.base.stages, self.base.downsamples, self.base.outnorms)):
            for blk in blocks:
                x = blk(x)
            outs.append(on(x))
            if s_idx < 3:
                x = ds(x)
        return s2, outs  # s2: 48ch, outs: [s4(96), s8(192), s16(384), s32(768)]


# =============================================================================
# 主干家族 #3: Early-Prior Width-0.625x ResNet-50 (~9.3M，官方 resnet50 精确切片) + 2D FFT FFC
# =============================================================================


class _BottleneckLite(nn.Module):
    def __init__(self, in_c: int, mid_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, mid_c, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_c)
        self.conv2 = nn.Conv2d(mid_c, mid_c, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_c)
        self.conv3 = nn.Conv2d(mid_c, out_c, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if (stride != 1 or in_c != out_c)
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + idt)


class SpectralFFCBlock(nn.Module):
    """跨领域信号处理模块：LaMa 风格 2D FFT Fast Fourier Convolution 全局频谱混合块（BF16 安全）。

    单层即拥有 1024×1024 整图周期性建筑阵列与全局相机倾角感受野。
    """

    def __init__(self, channels: int, ratio_global: float = 0.25):
        super().__init__()
        c_g = max(16, int(channels * ratio_global) // 8 * 8)
        self.c_g = c_g
        self.pre = nn.Sequential(nn.Conv2d(channels, c_g, 1, bias=False), _gn(c_g), nn.SiLU(inplace=True))
        self.spec_conv = nn.Sequential(
            nn.Conv2d(c_g * 2, c_g * 2, 1, bias=False),
            _gn(c_g * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_g * 2, c_g * 2, 1, bias=False),
        )
        self.post = nn.Sequential(nn.Conv2d(c_g, channels, 1, bias=False), _gn(channels))
        nn.init.zeros_(self.post[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.pre(x)
        h, w = g.shape[-2:]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            gf = g.float()
            fft = torch.fft.rfft2(gf, norm='ortho')  # [B, C, H, W//2+1] complex64
            ff = torch.cat([fft.real, fft.imag], dim=1)
            ff = self.spec_conv(ff)
            rc, ic = ff.chunk(2, dim=1)
            out_f = torch.fft.irfft2(torch.complex(rc, ic), s=(h, w), norm='ortho')
        return x + self.post(out_f.to(x.dtype))


class EarlyPriorResNet50LiteFFC(nn.Module):
    """宽 0.75× ResNet-50 (~13.5M，精准切片继承官方 resnet50 权重) + s8/s16 2D FFT 全局频谱块。"""

    out_channels = (192, 384, 768, 1536)

    def __init__(self, in_ch: int = 7, pretrained_r50_file: str | None = None):
        super().__init__()
        self.in_ch = int(in_ch)
        self.conv1 = nn.Conv2d(self.in_ch, 48, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_stage(48, 48, 192, blocks=3, stride=1)
        self.layer2 = self._make_stage(192, 96, 384, blocks=4, stride=2)
        self.layer3 = self._make_stage(384, 192, 768, blocks=6, stride=2)
        self.layer4 = self._make_stage(768, 384, 1536, blocks=3, stride=2)

        self.ffc_s8 = SpectralFFCBlock(384, ratio_global=0.25)
        self.ffc_s16 = SpectralFFCBlock(768, ratio_global=0.25)

        loaded = 'scratch'
        if pretrained_r50_file and Path(pretrained_r50_file).exists():
            loaded = self._load_r50_sliced(pretrained_r50_file)
        self.backend_info = f'early_r50_0.75x_ffc({loaded})'

    @staticmethod
    def _make_stage(in_c: int, mid_c: int, out_c: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_BottleneckLite(in_c, mid_c, out_c, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_BottleneckLite(out_c, mid_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def _load_r50_sliced(self, ckpt_path: str) -> str:
        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = raw['state_dict'] if isinstance(raw, dict) and 'state_dict' in raw else raw
        tgt = self.state_dict()
        matched = 0
        new_sd = {}
        for k, v in tgt.items():
            if k.startswith('ffc_'):
                continue
            src = sd.get(k)
            if src is None or src.ndim != v.ndim:
                continue
            if k == 'conv1.weight':
                w = torch.zeros_like(v)
                w[:, :3] = src[: v.shape[0], :3]
                new_sd[k] = w
                matched += 1
            elif all(s >= t for s, t in zip(src.shape, v.shape)):
                slices = tuple(slice(0, t) for t in v.shape)
                new_sd[k] = src[slices].contiguous()
                matched += 1
        self.load_state_dict(new_sd, strict=False)
        return f'r50_sliced:{matched}/{len(tgt)}'

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        s2 = self.relu(self.bn1(self.conv1(x)))  # 48ch, H/2
        f4 = self.layer1(self.maxpool(s2))  # 160ch, H/4
        f8 = self.ffc_s8(self.layer2(f4))  # 320ch, H/8
        f16 = self.ffc_s16(self.layer3(f8))  # 640ch, H/16
        f32 = self.layer4(f16)  # 1280ch, H/32
        return s2, [f4, f8, f16, f32]


# =============================================================================
# 实验 X1: Early-Prior HRNet-W18 × 2-Pass CascadePSP × CRM CAM × S0 3D Parallax
# =============================================================================


class X1EarlyCascadeCRMHRNet(nn.Module):
    """X1 (~13.0M): 精度线 S0 + CascadePSP + CRM 三大已证实赢家的最纯粹轻量融合。"""

    def __init__(self, pretrained_w32_file: str | None = None):
        super().__init__()
        self.encoder = EarlyPriorHRNetW18(in_ch=7, pretrained_w32_file=pretrained_w32_file)
        self.s2_stem = ShallowEdgeStemS2(in_ch=7, out_ch=32)
        self.decoder = MultiScaleCascadeCAMDecoder(
            stage_channels=self.encoder.out_channels,
            s2_ch=32,
            raw_ch=7,
            fpn_dim=96,
            use_cam=True,
        )
        self.aux_3d_head = TrainOnly3DParallaxHead(in_ch=96)
        self.backbone_info = self.encoder.backend_info
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def count_infer_params(self) -> int:
        # 严格按整网总参汇报（即便包含训练期 3D 头也远低于 20M）
        return sum(p.numel() for p in self.parameters())

    def _pass(self, norm_rgb: torch.Tensor, prior: torch.Tensor, dist_p: torch.Tensor, seg1: torch.Tensor, seg2: torch.Tensor, return_3d: bool) -> dict:
        x7 = torch.cat([norm_rgb, prior, dist_p, seg1, seg2], dim=1)
        feats = self.encoder(x7)
        s2 = self.s2_stem(x7)
        out = self.decoder(feats, s2, x7)
        if return_3d:
            out['aux_3d'] = self.aux_3d_head(out['p4_feat'])
        return out

    def forward_step1(self, rgb: torch.Tensor, prior: torch.Tensor, return_3d: bool = True) -> tuple[dict, dict]:
        rgb_p, hw = pad_to_32(rgb)
        pri_p, _ = pad_to_32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        dist_p = compute_fast_dist_field_gpu(pri_p)
        o1 = self._pass(norm_rgb, pri_p, dist_p, pri_p, pri_p, return_3d=return_3d)
        o1['hw'] = hw
        ctx = {'norm_rgb': norm_rgb, 'pri_p': pri_p, 'dist_p': dist_p, 'hw': hw}
        return o1, ctx

    def forward_step2(self, ctx: dict, o1: dict, return_3d: bool = False) -> dict:
        H, W = ctx['pri_p'].shape[-2:]
        p1_s8 = F.interpolate(torch.sigmoid(o1['l8'].detach()), size=(H, W), mode='bilinear', align_corners=False)
        p1_s4 = F.interpolate(torch.sigmoid(o1['l4'].detach()), size=(H, W), mode='bilinear', align_corners=False)
        o2 = self._pass(ctx['norm_rgb'], ctx['pri_p'], ctx['dist_p'], p1_s8, p1_s4, return_3d=return_3d)
        o2['hw'] = ctx['hw']
        return o2

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o1, ctx = self.forward_step1(rgb, prior, return_3d=False)
        o2 = self.forward_step2(ctx, o1, return_3d=False)
        hw = ctx['hw']
        p1 = torch.sigmoid(unpad_hw(o1['l1'], hw).float())
        p2 = torch.sigmoid(unpad_hw(o2['l1'], hw).float())
        p4 = torch.sigmoid(unpad_hw(F.interpolate(o2['l4'], size=o2['l1'].shape[-2:], mode='bilinear', align_corners=False), hw).float())
        return p1, p2, p4, prior


# =============================================================================
# 实验 X2: 控制论/DEQ 误差创新与不确定性熵闭环反馈 × Early-Prior Lite-VMamba-T
# =============================================================================


class X2DEQErrorFeedbackMamba(nn.Module):
    """X2 (~16.5M): 控制论/DEQ 误差创新 (p-prior) + 不确定性熵 4p(1-p) 闭环反馈 × 早融合全局 SSM 主干。

    训练期 2 步闭环、推理期 3 步平衡不动点（零额外参数、全图 O(N) 感受野）。
    """

    def __init__(self, pretrained_vmamba_file: str | None = None, vendor_dir: str | None = None, infer_steps: int = 3):
        super().__init__()
        self.infer_steps = int(infer_steps)
        # 6 通道控制反馈信号: [prior, dist_prior, p_prev, (p_prev - prior), 4*p_prev*(1-p_prev), rgb_grad]
        self.encoder = EarlyPriorLiteVMambaT(extra_ch=6, pretrained_file=pretrained_vmamba_file, vendor_dir=vendor_dir)
        self.s2_edge = ShallowEdgeStemS2(in_ch=9, out_ch=32)
        self.s2_merge = nn.Sequential(
            nn.Conv2d(48 + 32, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
        )
        self.decoder = MultiScaleCascadeCAMDecoder(
            stage_channels=self.encoder.out_channels,
            s2_ch=48,
            raw_ch=9,
            fpn_dim=96,
            use_cam=True,
        )
        self.aux_3d_head = TrainOnly3DParallaxHead(in_ch=96)
        self.backbone_info = self.encoder.backend_info
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def count_infer_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _pass(self, norm_rgb: torch.Tensor, prior: torch.Tensor, dist_p: torch.Tensor, rgb_grad: torch.Tensor, p_prev: torch.Tensor, return_3d: bool) -> dict:
        err_innov = p_prev - prior
        uncertainty = 4.0 * p_prev * (1.0 - p_prev)
        extra6 = torch.cat([prior, dist_p, p_prev, err_innov, uncertainty, rgb_grad], dim=1)
        raw9 = torch.cat([norm_rgb, extra6], dim=1)
        s2_mamba, feats = self.encoder(norm_rgb, extra6)
        s2_e = self.s2_edge(raw9)
        s2_fused = self.s2_merge(torch.cat([s2_mamba, s2_e], dim=1))
        out = self.decoder(feats, s2_fused, raw9)
        if return_3d:
            out['aux_3d'] = self.aux_3d_head(out['p4_feat'])
        return out

    def forward_step1(self, rgb: torch.Tensor, prior: torch.Tensor, return_3d: bool = True) -> tuple[dict, dict]:
        rgb_p, hw = pad_to_32(rgb)
        pri_p, _ = pad_to_32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        dist_p = compute_fast_dist_field_gpu(pri_p)
        rgb_grad = compute_rgb_grad_mag(rgb_p)
        o1 = self._pass(norm_rgb, pri_p, dist_p, rgb_grad, pri_p, return_3d=return_3d)
        o1['hw'] = hw
        ctx = {'norm_rgb': norm_rgb, 'pri_p': pri_p, 'dist_p': dist_p, 'rgb_grad': rgb_grad, 'hw': hw}
        return o1, ctx

    def forward_step2(self, ctx: dict, o1: dict, return_3d: bool = False) -> dict:
        p1 = torch.sigmoid(o1['l1'].detach()).to(ctx['pri_p'].dtype)
        o2 = self._pass(ctx['norm_rgb'], ctx['pri_p'], ctx['dist_p'], ctx['rgb_grad'], p1, return_3d=return_3d)
        o2['hw'] = ctx['hw']
        return o2

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o1, ctx = self.forward_step1(rgb, prior, return_3d=False)
        o_cur = o1
        for _ in range(max(1, self.infer_steps - 1)):
            o_cur = self.forward_step2(ctx, o_cur, return_3d=False)
        hw = ctx['hw']
        p1 = torch.sigmoid(unpad_hw(o1['l1'], hw).float())
        pf = torch.sigmoid(unpad_hw(o_cur['l1'], hw).float())
        p4 = torch.sigmoid(unpad_hw(F.interpolate(o_cur['l4'], size=o_cur['l1'].shape[-2:], mode='bilinear', align_corners=False), hw).float())
        return p1, pf, p4, prior


# =============================================================================
# 实验 X3: 视频光流/医学图像配准范式 — 4D 局部相关体自监督刚性位移配准 → 2 步级联精修
# =============================================================================


class FastCorrRegistrationHead(nn.Module):
    """低显存 4D 局部相关体（半径 R=4，81 维匹配响应）+ 多尺度平滑刚性位移场回归器。"""

    def __init__(self, f8_ch: int = 256, f4_ch: int = 128, corr_dim: int = 48, radius: int = 4, max_shift_px: float = 24.0):
        super().__init__()
        self.radius = int(radius)
        self.max_shift_px = float(max_shift_px)
        self.img_proj = nn.Sequential(nn.Conv2d(f8_ch, corr_dim, 1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True))
        self.pri_proj = nn.Sequential(
            nn.Conv2d(2, 24, 3, stride=2, padding=1, bias=False), _gn(24), nn.SiLU(inplace=True),
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False), _gn(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, corr_dim, 3, stride=2, padding=1, bias=False), _gn(corr_dim), nn.SiLU(inplace=True),
        )
        corr_ch = (2 * self.radius + 1) ** 2
        self.s8_flow = nn.Sequential(
            nn.Conv2d(corr_ch + corr_dim + 2, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 2, 1),
        )
        nn.init.zeros_(self.s8_flow[-1].weight)
        nn.init.zeros_(self.s8_flow[-1].bias)

        self.s4_refine = nn.Sequential(
            nn.Conv2d(f4_ch + 2 + 2, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )
        nn.init.zeros_(self.s4_refine[-1].weight)
        nn.init.zeros_(self.s4_refine[-1].bias)

    def _local_corr_s8(self, f_img: torch.Tensor, f_pri: torch.Tensor) -> torch.Tensor:
        r = self.radius
        q = F.normalize(f_img.float(), dim=1, eps=1e-5)
        k = F.normalize(f_pri.float(), dim=1, eps=1e-5)
        k_pad = F.pad(k, (r, r, r, r), mode='replicate')
        _, _, h, w = q.shape
        vols = []
        for dy in range(-r, r + 1):
            y0 = dy + r
            for dx in range(-r, r + 1):
                x0 = dx + r
                vols.append((q * k_pad[:, :, y0 : y0 + h, x0 : x0 + w]).sum(dim=1, keepdim=True))
        return torch.cat(vols, dim=1).to(f_img.dtype)

    def forward(self, f8: torch.Tensor, f4: torch.Tensor, prior_full: torch.Tensor, dist_full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pri2 = torch.cat([prior_full, dist_full], dim=1)
        fi = self.img_proj(f8)
        fp = self.pri_proj(pri2)
        if fp.shape[-2:] != fi.shape[-2:]:
            fp = F.interpolate(fp, size=fi.shape[-2:], mode='bilinear', align_corners=False)
        corr = self._local_corr_s8(fi, fp)
        pri_s8 = F.interpolate(pri2, size=fi.shape[-2:], mode='bilinear', align_corners=False)
        flow_s8 = torch.tanh(self.s8_flow(torch.cat([corr, fi, pri_s8], dim=1)).float()) * self.max_shift_px

        flow_up = F.interpolate(flow_s8, size=f4.shape[-2:], mode='bilinear', align_corners=False)
        pri_s4 = F.interpolate(pri2, size=f4.shape[-2:], mode='bilinear', align_corners=False)
        delta_s4 = torch.tanh(self.s4_refine(torch.cat([f4, pri_s4, (flow_up / self.max_shift_px).to(f4.dtype)], dim=1)).float()) * 6.0
        flow_s4 = (flow_up + delta_s4).clamp(-self.max_shift_px, self.max_shift_px)
        # 在原分辨率上生成显式配准后的 prior_warped
        H, W = prior_full.shape[-2:]
        flow_full = F.interpolate(flow_s4, size=(H, W), mode='bilinear', align_corners=False)
        prior_warped = warp_with_pixel_flow(prior_full, flow_full).clamp(0.0, 1.0)
        return flow_s4, prior_warped


class X3FlowMorphCascadeHRNet(nn.Module):
    """X3 (~14.0M): 显式 4D 相关体自监督配准 (SHIFT 专杀) → 权重共享 HRNet-W18 2 步级联精修。"""

    def __init__(self, pretrained_w32_file: str | None = None):
        super().__init__()
        # 7ch 输入: [RGB(3), orig_prior, dist_prior, warped_prior, prev_s4]
        self.encoder = EarlyPriorHRNetW18(in_ch=7, pretrained_w32_file=pretrained_w32_file)
        self.s2_stem = ShallowEdgeStemS2(in_ch=7, out_ch=32)
        self.reg_head = FastCorrRegistrationHead(
            f8_ch=self.encoder.out_channels[1],
            f4_ch=self.encoder.out_channels[0],
            corr_dim=48,
            radius=4,
            max_shift_px=24.0,
        )
        self.decoder = MultiScaleCascadeCAMDecoder(
            stage_channels=self.encoder.out_channels,
            s2_ch=32,
            raw_ch=7,
            fpn_dim=96,
            use_cam=True,
        )
        self.aux_3d_head = TrainOnly3DParallaxHead(in_ch=96)
        self.backbone_info = self.encoder.backend_info
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def count_infer_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_step1(self, rgb: torch.Tensor, prior: torch.Tensor, return_3d: bool = True) -> tuple[dict, dict]:
        rgb_p, hw = pad_to_32(rgb)
        pri_p, _ = pad_to_32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        dist_p = compute_fast_dist_field_gpu(pri_p)
        x7 = torch.cat([norm_rgb, pri_p, dist_p, pri_p, pri_p], dim=1)
        feats = self.encoder(x7)
        s2 = self.s2_stem(x7)
        flow_s4, prior_warped = self.reg_head(feats[1], feats[0], pri_p, dist_p)
        o1 = self.decoder(feats, s2, x7)
        o1['flow_s4'] = flow_s4
        o1['prior_warped'] = prior_warped
        o1['hw'] = hw
        if return_3d:
            o1['aux_3d'] = self.aux_3d_head(o1['p4_feat'])
        ctx = {'norm_rgb': norm_rgb, 'pri_p': pri_p, 'dist_p': dist_p, 'hw': hw}
        return o1, ctx

    def forward_step2(self, ctx: dict, o1: dict, return_3d: bool = False) -> dict:
        H, W = ctx['pri_p'].shape[-2:]
        w_pri = o1['prior_warped'].detach().to(ctx['pri_p'].dtype)
        p1_s4 = F.interpolate(torch.sigmoid(o1['l4'].detach()), size=(H, W), mode='bilinear', align_corners=False).to(ctx['pri_p'].dtype)
        x7 = torch.cat([ctx['norm_rgb'], ctx['pri_p'], ctx['dist_p'], w_pri, p1_s4], dim=1)
        feats = self.encoder(x7)
        s2 = self.s2_stem(x7)
        o2 = self.decoder(feats, s2, x7)
        o2['hw'] = ctx['hw']
        if return_3d:
            o2['aux_3d'] = self.aux_3d_head(o2['p4_feat'])
        return o2

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o1, ctx = self.forward_step1(rgb, prior, return_3d=False)
        o2 = self.forward_step2(ctx, o1, return_3d=False)
        hw = ctx['hw']
        p1 = torch.sigmoid(unpad_hw(o1['l1'], hw).float())
        p2 = torch.sigmoid(unpad_hw(o2['l1'], hw).float())
        pw = unpad_hw(o1['prior_warped'], hw).float()
        return p1, p2, pw, prior


# =============================================================================
# 实验 X4: 2D FFT 频谱全局混合 (LaMa FFC) + 先验条件化三层软背景剥离 × ResNet50-0.625x 级联
# =============================================================================


class PriorConditionedSoftPeeler(nn.Module):
    """先验条件化三层物理软背景剥离器：将联合特征软解耦为 [目标屋顶 / 非目标干扰(立面·阴影·未标厂房) / 净背景]。

    彻底解决旧版盲 RGB 剥离在 CLEAN 上误杀标注/幻觉未标厂房的根因。
    """

    def __init__(self, f4_ch: int = 160, fpn_dim: int = 96):
        super().__init__()
        self.decomp = nn.Sequential(
            nn.Conv2d(f4_ch + 2, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 1),  # [roof, distractor, clean_bg]
        )
        # 将剥离保留权重与干扰通道映射为对 FPN 特征的零初始化残差门控
        self.mod_proj = nn.Sequential(
            nn.Conv2d(3, fpn_dim, 1, bias=False),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.mod_proj[0].weight)

    def forward(self, f4: torch.Tensor, prior_full: torch.Tensor, dist_full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pri_s4 = F.interpolate(torch.cat([prior_full, dist_full], dim=1), size=f4.shape[-2:], mode='bilinear', align_corners=False)
        peel_logits = self.decomp(torch.cat([f4, pri_s4], dim=1))  # [B, 3, H/4, W/4]
        peel_probs = F.softmax(peel_logits.float(), dim=1).to(f4.dtype)
        # 零初始化 Sigmoid=0.5 -> 2.0*mod = 1.0 恒等起步，随训练自适应压制立面/阴影/未标干扰
        mod = 2.0 * self.mod_proj(peel_probs)
        return peel_logits, mod


class X4SpectralFFCCondPeelR50Lite(nn.Module):
    """X4 (~13.5M): ResNet50-0.625x (R50 切片) + 2D FFT FFC 全局频谱块 + 先验条件化软背景剥离 + 2 步级联。"""

    def __init__(self, pretrained_r50_file: str | None = None):
        super().__init__()
        self.encoder = EarlyPriorResNet50LiteFFC(in_ch=7, pretrained_r50_file=pretrained_r50_file)
        self.peeler = PriorConditionedSoftPeeler(f4_ch=self.encoder.out_channels[0], fpn_dim=96)
        self.decoder = MultiScaleCascadeCAMDecoder(
            stage_channels=self.encoder.out_channels,
            s2_ch=48,
            raw_ch=7,
            fpn_dim=96,
            use_cam=True,
        )
        self.aux_3d_head = TrainOnly3DParallaxHead(in_ch=96)
        self.backbone_info = self.encoder.backend_info
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def count_infer_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _pass(self, norm_rgb: torch.Tensor, prior: torch.Tensor, dist_p: torch.Tensor, seg1: torch.Tensor, seg2: torch.Tensor, return_3d: bool) -> dict:
        x7 = torch.cat([norm_rgb, prior, dist_p, seg1, seg2], dim=1)
        s2, feats = self.encoder(x7)
        peel_logits, mod_s4 = self.peeler(feats[0], prior, dist_p)
        out = self.decoder(feats, s2, x7, extra_s4_mod=mod_s4)
        out['peel_logits_s4'] = peel_logits
        if return_3d:
            out['aux_3d'] = self.aux_3d_head(out['p4_feat'])
        return out

    def forward_step1(self, rgb: torch.Tensor, prior: torch.Tensor, return_3d: bool = True) -> tuple[dict, dict]:
        rgb_p, hw = pad_to_32(rgb)
        pri_p, _ = pad_to_32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        dist_p = compute_fast_dist_field_gpu(pri_p)
        o1 = self._pass(norm_rgb, pri_p, dist_p, pri_p, pri_p, return_3d=return_3d)
        o1['hw'] = hw
        ctx = {'norm_rgb': norm_rgb, 'pri_p': pri_p, 'dist_p': dist_p, 'hw': hw}
        return o1, ctx

    def forward_step2(self, ctx: dict, o1: dict, return_3d: bool = False) -> dict:
        H, W = ctx['pri_p'].shape[-2:]
        p1_s8 = F.interpolate(torch.sigmoid(o1['l8'].detach()), size=(H, W), mode='bilinear', align_corners=False).to(ctx['pri_p'].dtype)
        p1_s4 = F.interpolate(torch.sigmoid(o1['l4'].detach()), size=(H, W), mode='bilinear', align_corners=False).to(ctx['pri_p'].dtype)
        o2 = self._pass(ctx['norm_rgb'], ctx['pri_p'], ctx['dist_p'], p1_s8, p1_s4, return_3d=return_3d)
        o2['hw'] = ctx['hw']
        return o2

    @torch.no_grad()
    def predict_prob(self, rgb: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o1, ctx = self.forward_step1(rgb, prior, return_3d=False)
        o2 = self.forward_step2(ctx, o1, return_3d=False)
        hw = ctx['hw']
        p1 = torch.sigmoid(unpad_hw(o1['l1'], hw).float())
        p2 = torch.sigmoid(unpad_hw(o2['l1'], hw).float())
        peel_roof = F.softmax(o2['peel_logits_s4'].float(), dim=1)[:, 0:1]
        pr = unpad_hw(F.interpolate(peel_roof, size=o2['l1'].shape[-2:], mode='bilinear', align_corners=False), hw)
        return p1, p2, pr, prior


def build_x_model(
    variant: str,
    pretrained_w32_file: str | None = None,
    pretrained_vmamba_file: str | None = None,
    pretrained_r50_file: str | None = None,
    vendor_dir: str | None = None,
) -> nn.Module:
    v = variant.strip().lower()
    if v == 'x1':
        return X1EarlyCascadeCRMHRNet(pretrained_w32_file=pretrained_w32_file)
    if v == 'x2':
        return X2DEQErrorFeedbackMamba(pretrained_vmamba_file=pretrained_vmamba_file, vendor_dir=vendor_dir, infer_steps=3)
    if v == 'x3':
        return X3FlowMorphCascadeHRNet(pretrained_w32_file=pretrained_w32_file)
    if v == 'x4':
        return X4SpectralFFCCondPeelR50Lite(pretrained_r50_file=pretrained_r50_file)
    raise ValueError(f'未知实验变体: {variant}，支持 x1 / x2 / x3 / x4')
