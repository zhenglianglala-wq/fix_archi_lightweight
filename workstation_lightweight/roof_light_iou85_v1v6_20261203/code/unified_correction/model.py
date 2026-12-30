"""统一屋顶标注纠错模型 v2：单主干多尺度纯影像编码 + 轻量先验编码 + 可选几何对齐 + Logit 连续残差 + 三尺度非线性差分接受头。

支持多骨干切换：resnet18 / resnet50 / mit_b2。
核心修复与增强：
1. 动态适配各骨干输出通道（兼容 MiT-B2 stride 2 零通道）；
2. 四尺度 FPN 纯影像语义头（1/4, 1/8, 1/16, 1/32），提升整栋漏标与复杂屋顶判别力；
3. Logit 空间连续门控残差更新，消除概率空间 clamp 梯度截断并与 0.5 翻转监督对齐；
4. 可选可微 2D 位移对齐头（OffsetWarpHead），针对 6-24px 整体偏移先对齐再精修；
5. 三尺度非线性掩膜差分接受头（1/4, 1/8, 1/16），默认 detach 输入以消除与提议头的梯度冲突；
6. 支持通过 forward(run_rollout=True) 执行完整多轮闭环，彻底修复 DDP 绕过问题。
"""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def replace_batchnorm_with_groupnorm(module: nn.Module) -> None:
    """将解码器中的 BatchNorm2d 替换为 GroupNorm，避免轮间/跨卡统计量污染。"""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            groups = min(8, child.num_features)
            while child.num_features % groups:
                groups -= 1
            replacement = nn.GroupNorm(groups, child.num_features, eps=child.eps)
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                replacement.bias.copy_(child.bias)
            setattr(module, name, replacement)
        else:
            replace_batchnorm_with_groupnorm(child)


def _gn(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _prob_to_logit(prob: torch.Tensor, eps: float = 0.02) -> torch.Tensor:
    p = prob.float().clamp(eps, 1.0 - eps)
    return torch.log(p / (1.0 - p))


class PriorPyramidEncoder(nn.Module):
    """轻量级多尺度先验编码器：将 [当前概率, 上一轮实际修改] 编码到 5 个空间步幅 (2, 4, 8, 16, 32)。"""

    def __init__(self, in_channels: int = 2, out_channels: tuple[int, ...] = (16, 16, 32, 64, 64)):
        super().__init__()
        self.out_channels = out_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_channels[0], 3, stride=2, padding=1, bias=False),
            _gn(out_channels[0]),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(out_channels[0], out_channels[1], 3, stride=2, padding=1, bias=False),
            _gn(out_channels[1]),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(out_channels[1], out_channels[2], 3, stride=2, padding=1, bias=False),
            _gn(out_channels[2]),
            nn.SiLU(inplace=True),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(out_channels[2], out_channels[3], 3, stride=2, padding=1, bias=False),
            _gn(out_channels[3]),
            nn.SiLU(inplace=True),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(out_channels[3], out_channels[4], 3, stride=2, padding=1, bias=False),
            _gn(out_channels[4]),
            nn.SiLU(inplace=True),
        )

    def forward(self, prior_state: torch.Tensor) -> list[torch.Tensor]:
        p1 = self.stem(prior_state)    # stride 2
        p2 = self.stage1(p1)           # stride 4
        p3 = self.stage2(p2)           # stride 8
        p4 = self.stage3(p3)           # stride 16
        p5 = self.stage4(p4)           # stride 32
        return [p1, p2, p3, p4, p5]


class MultiScaleDiffFusion(nn.Module):
    """在每个有效编码尺度上将纯影像特征与先验特征拼接残差融合。"""

    def __init__(self, img_channels: int, prior_channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(img_channels + prior_channels, img_channels, 1, bias=False),
            _gn(img_channels),
            nn.SiLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.full((1, img_channels, 1, 1), 0.1))

    def forward(self, img_feat: torch.Tensor, prior_feat: torch.Tensor) -> torch.Tensor:
        fused = self.proj(torch.cat([img_feat, prior_feat], dim=1))
        return img_feat + self.alpha * fused


class ConflictGatedFusion(nn.Module):
    """M4 冲突门控注意力融合：显式建模纯影像与标注先验的一致/冲突程度，冲突区放大影像证据、一致区保持先验。"""

    def __init__(self, img_channels: int, prior_channels: int):
        super().__init__()
        mid = max(16, min(64, img_channels // 4))
        self.img_q = nn.Sequential(nn.Conv2d(img_channels, mid, 1, bias=False), _gn(mid), nn.SiLU(inplace=True))
        self.prior_k = nn.Sequential(nn.Conv2d(prior_channels, mid, 1, bias=False), _gn(mid), nn.SiLU(inplace=True))
        # 由 [img_q, prior_k, |img_q - prior_k|] 预测逐像素冲突门控（空间+通道）
        self.conflict_gate = nn.Sequential(
            nn.Conv2d(mid * 3, mid, 3, padding=1, bias=False),
            _gn(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 1, 1),
            nn.Sigmoid(),
        )
        self.prior_v = nn.Sequential(
            nn.Conv2d(img_channels + prior_channels, img_channels, 1, bias=False),
            _gn(img_channels),
            nn.SiLU(inplace=True),
        )
        self.img_enhance = nn.Sequential(
            nn.Conv2d(img_channels, img_channels, 3, padding=1, bias=False),
            _gn(img_channels),
            nn.SiLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.full((1, img_channels, 1, 1), 0.1))

    def forward(self, img_feat: torch.Tensor, prior_feat: torch.Tensor) -> torch.Tensor:
        q = self.img_q(img_feat)
        k = self.prior_k(prior_feat)
        conflict = self.conflict_gate(torch.cat([q, k, (q - k).abs()], dim=1))  # [B, 1, H, W]
        # 冲突高 -> 放大纯影像增强分支；冲突低 -> 保留先验融合分支
        prior_fused = self.prior_v(torch.cat([img_feat, prior_feat], dim=1))
        img_boost = self.img_enhance(img_feat)
        mixed = conflict * img_boost + (1.0 - conflict) * prior_fused
        return img_feat + self.alpha * mixed


class LightweightASPP(nn.Module):
    """M2 多尺度空洞金字塔上下文模块（rates=1, 6, 12, 18 + 全局池化），扩大屋顶语义感受野以改善整栋漏标。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        mid = max(32, out_channels // 4)
        self.b0 = nn.Sequential(nn.Conv2d(in_channels, mid, 1, bias=False), _gn(mid), nn.SiLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(in_channels, mid, 3, padding=6, dilation=6, bias=False), _gn(mid), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(in_channels, mid, 3, padding=12, dilation=12, bias=False), _gn(mid), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(in_channels, mid, 3, padding=18, dilation=18, bias=False), _gn(mid), nn.SiLU(inplace=True))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, mid, 1, bias=False), nn.SiLU(inplace=True))
        self.proj = nn.Sequential(
            nn.Conv2d(mid * 5, out_channels, 1, bias=False),
            _gn(out_channels),
            nn.SiLU(inplace=True),
        )
        self.res_scale = nn.Parameter(torch.full((1, out_channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        p = F.interpolate(self.pool(x), size=(h, w), mode='bilinear', align_corners=False)
        out = self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x), p], dim=1))
        return x + self.res_scale * out


class HighFreqBoundaryBranch(nn.Module):
    """M3 显式高频边缘引导分支：用固定 Sobel 核提取影像屋顶锐利边缘与当前标注轮廓差异，送入提议头。"""

    def __init__(self, out_channels: int = 8):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', kx)
        self.register_buffer('sobel_y', ky)
        # 输入: 影像灰度梯度幅值(1) + 标注轮廓梯度幅值(1) + 两者乘积(对齐边缘)(1) + 两者差值(错位边缘)(1) = 4
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, out_channels, 3, padding=1, bias=False),
            _gn(out_channels),
            nn.SiLU(inplace=True),
        )

    def _grad_mag(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.sobel_x.to(x.dtype), padding=1)
        gy = F.conv2d(x, self.sobel_y.to(x.dtype), padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, rgb: torch.Tensor, current_prob: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        img_edge = self._grad_mag(gray)
        mask_edge = self._grad_mag(current_prob)
        feat = torch.cat([img_edge, mask_edge, img_edge * mask_edge, img_edge - mask_edge], dim=1)
        return self.net(feat)


class MultiScaleRGBHead(nn.Module):
    """四尺度 FPN 纯影像屋顶语义头（融合 stride 4/8/16/32），提升大屋顶与整栋漏标召回。"""

    def __init__(self, stage_channels: tuple[int, int, int, int], fpn_dim: int = 32):
        super().__init__()
        self.laterals = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, fpn_dim, 1, bias=False),
                _gn(fpn_dim),
                nn.SiLU(inplace=True),
            )
            for c in stage_channels
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * 4, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, feats_s2_to_s5: list[torch.Tensor], out_hw: tuple[int, int]) -> torch.Tensor:
        target_s2 = feats_s2_to_s5[0].shape[-2:]
        projected = []
        for feat, lateral in zip(feats_s2_to_s5, self.laterals):
            p = lateral(feat)
            if p.shape[-2:] != target_s2:
                p = F.interpolate(p, size=target_s2, mode='bilinear', align_corners=False)
            projected.append(p)
        logits_s2 = self.fuse(torch.cat(projected, dim=1))
        return F.interpolate(logits_s2, size=out_hw, mode='bilinear', align_corners=False)


class OffsetWarpHead(nn.Module):
    """可微 2D 位移对齐头：在 stride 4 预测平滑位移场并对齐当前屋顶概率图，专攻整体偏移。"""

    def __init__(self, img_c2: int, img_c3: int, prior_c2: int = 16, max_shift_px: float = 24.0):
        super().__init__()
        self.max_shift_px = float(max_shift_px)
        self.proj_s2 = nn.Sequential(nn.Conv2d(img_c2, 32, 1, bias=False), _gn(32), nn.SiLU(inplace=True))
        self.proj_s3 = nn.Sequential(nn.Conv2d(img_c3, 32, 1, bias=False), _gn(32), nn.SiLU(inplace=True))
        self.flow_net = nn.Sequential(
            nn.Conv2d(32 + 32 + prior_c2 + 1, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 1),  # [dx, dy, gate_logit]
        )
        # 零初始化末层位移权重，确保初始为恒等映射不破坏已对齐标注
        nn.init.zeros_(self.flow_net[-1].weight)
        with torch.no_grad():
            self.flow_net[-1].bias.copy_(torch.tensor([0.0, 0.0, -2.0]))

    def forward(
        self,
        img_s2: torch.Tensor,
        img_s3: torch.Tensor,
        prior_s2: torch.Tensor,
        rgb_prob: torch.Tensor,
        current_prob: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = current_prob.shape[-2:]
        s2_hw = img_s2.shape[-2:]
        f2 = self.proj_s2(img_s2)
        f3 = F.interpolate(self.proj_s3(img_s3), size=s2_hw, mode='bilinear', align_corners=False)
        rgb_s2 = F.avg_pool2d(rgb_prob, 4, stride=4)
        out_s2 = self.flow_net(torch.cat([f2, f3, prior_s2, rgb_s2], dim=1))
        out_full = F.interpolate(out_s2, size=(h, w), mode='bilinear', align_corners=False)

        flow_px = torch.tanh(out_full[:, :2]) * self.max_shift_px  # [B, 2, H, W]
        warp_gate = torch.sigmoid(out_full[:, 2:3])

        # 构建归一化采样网格 (align_corners=False)
        yy = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=current_prob.device, dtype=torch.float32)
        xx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=current_prob.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing='ij')
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(len(current_prob), -1, -1, -1)

        dx_norm = flow_px[:, 0].float() * (2.0 / max(w, 1))
        dy_norm = flow_px[:, 1].float() * (2.0 / max(h, 1))
        sample_grid = base_grid + torch.stack([dx_norm, dy_norm], dim=-1)

        warped = F.grid_sample(
            current_prob.float(),
            sample_grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        ).to(current_prob.dtype)
        aligned = current_prob + warp_gate * (warped - current_prob)
        return aligned.clamp(0.0, 1.0), flow_px * warp_gate


class _ScaleAcceptBranch(nn.Module):
    """单尺度非线性影像-掩膜差分分支：保留绝对当前/候选状态与差分交互。"""

    def __init__(self, img_channels: int, out_channels: int = 24):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Conv2d(img_channels, 32, 1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
        )
        self.mask_embed = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(32 + 24, out_channels, 3, padding=1, bias=False),
            _gn(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, img_feat: torch.Tensor, cur_s: torch.Tensor, cand_s: torch.Tensor) -> torch.Tensor:
        mask_in = torch.cat([cur_s, cand_s, cand_s - cur_s], dim=1)
        m_feat = self.mask_embed(mask_in)
        i_feat = self.img_proj(img_feat)
        return self.fuse(torch.cat([i_feat, m_feat], dim=1))


class MultiScaleAcceptHead(nn.Module):
    """三尺度非线性影像-掩膜差分接受头（1/4, 1/8, 1/16），预测 [修复(0), 损坏(1), 中性(2)]。"""

    def __init__(self, dec_channels: int, img_c2: int, img_c3: int, img_c4: int):
        super().__init__()
        self.branch_s2 = _ScaleAcceptBranch(img_c2, out_channels=24)
        self.branch_s3 = _ScaleAcceptBranch(img_c3, out_channels=24)
        self.branch_s4 = _ScaleAcceptBranch(img_c4, out_channels=24)

        in_ch = dec_channels + 24 * 3 + 1 + 6  # dec(16) + 3 scales(72) + rgb_prob(1) + scalars(6)
        self.classifier = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 6, 1),  # 2 actions (add, erase) x 3 outcomes (repair, damage, neutral)
        )

    def forward(
        self,
        dec_feat: torch.Tensor,
        img_s2: torch.Tensor,
        img_s3: torch.Tensor,
        img_s4: torch.Tensor,
        rgb_prob: torch.Tensor,
        current: torch.Tensor,
        candidate: torch.Tensor,
        history: torch.Tensor,
    ) -> torch.Tensor:
        out_hw = current.shape[-2:]
        delta = candidate - current

        f2 = self.branch_s2(img_s2, F.avg_pool2d(current, 4, 4), F.avg_pool2d(candidate, 4, 4))
        f3 = self.branch_s3(img_s3, F.avg_pool2d(current, 8, 8), F.avg_pool2d(candidate, 8, 8))
        f4 = self.branch_s4(img_s4, F.avg_pool2d(current, 16, 16), F.avg_pool2d(candidate, 16, 16))

        f2_up = F.interpolate(f2, size=out_hw, mode='bilinear', align_corners=False)
        f3_up = F.interpolate(f3, size=out_hw, mode='bilinear', align_corners=False)
        f4_up = F.interpolate(f4, size=out_hw, mode='bilinear', align_corners=False)

        scalars = torch.cat(
            [
                current,
                candidate,
                delta,
                history,
                (delta > 0).to(current.dtype),
                (delta < 0).to(current.dtype),
            ],
            dim=1,
        )
        combined = torch.cat([dec_feat, f2_up, f3_up, f4_up, rgb_prob, scalars], dim=1)
        both = self.classifier(combined).reshape(len(current), 2, 3, *out_hw)
        action = (delta < 0).long()  # 0: add (delta >= 0), 1: erase (delta < 0)
        return both.gather(1, action.unsqueeze(2).expand(-1, -1, 3, -1, -1)).squeeze(1)


def _load_encoder_weights(encoder: nn.Module, weight_file: str) -> None:
    path = Path(weight_file)
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        state = load_file(str(path), device='cpu')
    else:
        state = torch.load(str(path), map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    state = {k: v for k, v in state.items() if not k.startswith('fc.') and not k.startswith('head.')}
    # 兼容 MixVisionTransformerEncoder.load_state_dict 不接受 strict 参数
    try:
        encoder.load_state_dict(state, strict=True)
    except TypeError:
        encoder.load_state_dict(state)


class UnifiedRoofCorrector(nn.Module):
    """统一屋顶纠错网络 v2：单图像主干 + 轻量先验编码 + 可选几何对齐 + Logit 残差 + 多尺度非线性接受头。"""

    def __init__(
        self,
        encoder_name: str = 'resnet18',
        imagenet_file: str | None = None,
        vendor_dir: str | None = None,
        use_warp: bool = False,
        use_aspp: bool = False,
        use_highfreq: bool = False,
        use_conflict_fusion: bool = False,
        use_logit_residual: bool = True,
        logit_scale: float = 8.0,
        detach_accept_inputs: bool = True,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.use_warp = bool(use_warp)
        self.use_aspp = bool(use_aspp)
        self.use_highfreq = bool(use_highfreq)
        self.use_conflict_fusion = bool(use_conflict_fusion)
        self.use_logit_residual = bool(use_logit_residual)
        self.logit_scale = float(logit_scale)
        self.detach_accept_inputs = bool(detach_accept_inputs)

        from .backbones import build_encoder_and_decoder
        self.rgb_encoder, self.decoder, enc_channels = build_encoder_and_decoder(
            encoder_name=encoder_name,
            imagenet_file=imagenet_file,
            vendor_dir=vendor_dir,
        )
        self.enc_channels = enc_channels
        self.prior_encoder = PriorPyramidEncoder(in_channels=2, out_channels=(16, 16, 32, 64, 64))
        fusion_cls = ConflictGatedFusion if self.use_conflict_fusion else MultiScaleDiffFusion
        self.fusions = nn.ModuleList([
            fusion_cls(ic, pc) if ic > 0 else nn.Identity()
            for ic, pc in zip(enc_channels[1:], self.prior_encoder.out_channels)
        ])

        # 可选 M2: 多尺度空洞金字塔上下文（作用于 stride 32 深层纯影像特征）
        self.aspp = LightweightASPP(enc_channels[5], enc_channels[5]) if self.use_aspp else None

        # 1. 四尺度 FPN 纯影像语义辅助头
        self.rgb_head = MultiScaleRGBHead(
            stage_channels=(enc_channels[2], enc_channels[3], enc_channels[4], enc_channels[5]),
            fpn_dim=32,
        )

        # 2. 可选 M1: 可微 2D 位移对齐头
        self.warp_head = (
            OffsetWarpHead(enc_channels[2], enc_channels[3], prior_c2=self.prior_encoder.out_channels[1])
            if self.use_warp
            else None
        )

        # 3. 可选 M3: 显式高频边缘引导分支
        self.highfreq_branch = HighFreqBoundaryBranch(out_channels=8) if self.use_highfreq else None
        prop_in_ch = 16 + 2 + (8 if self.use_highfreq else 0)

        # 4. 连续门控残差提议头
        self.proposal_head = nn.Sequential(
            nn.Conv2d(prop_in_ch, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )
        nn.init.normal_(self.proposal_head[-1].weight, std=0.05)
        with torch.no_grad():
            self.proposal_head[-1].bias.copy_(torch.tensor([0.0, -1.5]))

        # 5. 三尺度非线性影像-掩膜差分接受头
        self.accept_head = MultiScaleAcceptHead(
            dec_channels=16,
            img_c2=enc_channels[2],
            img_c3=enc_channels[3],
            img_c4=enc_channels[4],
        )

        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def freeze_for_accept_stage(self) -> None:
        """阶段 2 专用：冻结主干、先验、融合、解码与提议头，仅训练多尺度接受头。"""
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith('accept_head.')

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        # 保留 ImageNet CNN 编码器 BatchNorm 统计量
        for module in self.rgb_encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def encode_rgb(self, rgb: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """仅编码 RGB 影像（多轮推理只调用一次），输出多尺度特征与纯影像屋顶语义 logits。"""
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('彩色影像应为 [B, 3, H, W]')
        norm_rgb = (rgb - self.rgb_mean) / self.rgb_std
        img_feats = list(self.rgb_encoder(norm_rgb))
        # 保存原始未归一化 RGB 在 img_feats[0] 供高频边缘分支使用（decoder 不使用 img_feats[0] 通道统计）
        img_feats[0] = rgb
        if self.aspp is not None:
            img_feats[5] = self.aspp(img_feats[5])
        rgb_roof_logits = self.rgb_head(img_feats[2:6], rgb.shape[-2:])
        return img_feats, rgb_roof_logits

    def step_with_cached_rgb(
        self,
        img_feats: list[torch.Tensor],
        rgb_roof_logits: torch.Tensor,
        current_probability: torch.Tensor,
        last_change: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """复用已缓存的纯影像特征，执行单轮几何对齐（可选）、条件残差纠错与多尺度接受判别。"""
        prior_state = torch.cat([current_probability, last_change], dim=1)
        prior_feats = self.prior_encoder(prior_state)

        rgb_prob = torch.sigmoid(rgb_roof_logits.detach())
        if self.warp_head is not None:
            aligned_prob, flow_px = self.warp_head(
                img_feats[2], img_feats[3], prior_feats[1], rgb_prob, current_probability
            )
        else:
            aligned_prob = current_probability
            flow_px = None

        fused_feats = [img_feats[0]]
        for img_c, img_f, prior_f, fusion in zip(self.enc_channels[1:], img_feats[1:], prior_feats, self.fusions):
            if img_c > 0:
                fused_feats.append(fusion(img_f, prior_f))
            else:
                fused_feats.append(img_f)

        dec_feat = self.decoder(fused_feats)
        if self.highfreq_branch is not None:
            hf_feat = self.highfreq_branch(img_feats[0], aligned_prob)
            prop_in = torch.cat([dec_feat, rgb_prob, aligned_prob, hf_feat], dim=1)
        else:
            prop_in = torch.cat([dec_feat, rgb_prob, aligned_prob], dim=1)
        prop_out = self.proposal_head(prop_in)
        delta_raw = torch.tanh(prop_out[:, :1])
        gate = torch.sigmoid(prop_out[:, 1:2])

        if self.use_logit_residual:
            base_logit = _prob_to_logit(aligned_prob, eps=0.02)
            cand_logit = base_logit + (gate.float() * self.logit_scale * delta_raw.float())
            target_prob = torch.sigmoid(cand_logit).to(current_probability.dtype)
            # 当 gate -> 0 时严格退化为恒等映射 aligned_prob，避免在 0/1 边界产生 eps 漂移
            candidate = aligned_prob + gate * (target_prob - aligned_prob)
            raw_update = candidate - current_probability
        else:
            raw_update = gate * delta_raw
            candidate = (aligned_prob + raw_update).clamp(0.0, 1.0)
            cand_logit = _prob_to_logit(candidate)

        if self.detach_accept_inputs:
            accept_logits = self.accept_head(
                dec_feat=dec_feat.detach(),
                img_s2=img_feats[2].detach(),
                img_s3=img_feats[3].detach(),
                img_s4=img_feats[4].detach(),
                rgb_prob=rgb_prob.detach(),
                current=current_probability.detach(),
                candidate=candidate.detach(),
                history=last_change.detach(),
            )
        else:
            accept_logits = self.accept_head(
                dec_feat=dec_feat,
                img_s2=img_feats[2],
                img_s3=img_feats[3],
                img_s4=img_feats[4],
                rgb_prob=rgb_prob,
                current=current_probability,
                candidate=candidate,
                history=last_change,
            )

        out = {
            'candidate': candidate,
            'candidate_logit': cand_logit,
            'aligned_prob': aligned_prob,
            'delta': raw_update,
            'gate': gate,
            'accept_logits': accept_logits,
            'rgb_roof_logits': rgb_roof_logits,
        }
        if flow_px is not None:
            out['flow_px'] = flow_px
        return out

    def forward(
        self,
        rgb: torch.Tensor,
        current_probability: torch.Tensor,
        last_change: torch.Tensor | None = None,
        *,
        run_rollout: bool = False,
        rounds: int = 2,
        use_accept_gate: bool = True,
        accept_rule: dict[str, float] | None = None,
        early_stop_tol: float = 1e-3,
        detach_between_rounds: bool = True,
    ) -> dict:
        if run_rollout:
            from .rollout import run_episode
            return run_episode(
                self,
                rgb,
                current_probability,
                rounds=rounds,
                use_accept_gate=use_accept_gate,
                accept_rule=accept_rule,
                early_stop_tol=early_stop_tol,
                detach_between_rounds=detach_between_rounds,
            )

        shape = (len(rgb), 1, *rgb.shape[-2:])
        if current_probability.shape != shape:
            raise ValueError('当前标注概率必须与影像逐像素对齐')
        if last_change is None:
            last_change = torch.zeros_like(current_probability)
        elif last_change.shape != shape:
            raise ValueError('上一轮修改历史必须与影像逐像素对齐')

        img_feats, rgb_roof_logits = self.encode_rgb(rgb)
        return self.step_with_cached_rgb(img_feats, rgb_roof_logits, current_probability, last_change)
