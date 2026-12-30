"""GL-LightMamba 核心轻量组件、双骨干高分偏移分支与漏标专项单模块（O1 / O2-FG / O3）。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _gn(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def prob_to_logit(prob: torch.Tensor, eps: float = 0.02) -> torch.Tensor:
    p = prob.float().clamp(eps, 1.0 - eps)
    return torch.log(p / (1.0 - p))


class DSConvBlock(nn.Module):
    """标准轻量深度可分离卷积块（DWConv + GN + SiLU + PWConv + GN + SiLU）。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, dilation: int = 1):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size,
                stride=stride,
                padding=pad,
                dilation=dilation,
                groups=in_ch,
                bias=False,
            ),
            _gn(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StripDetailBlock(nn.Module):
    """对矩形屋顶直边敏感的轻量十字条带 + 3x3 残差细节块（用于双骨干 stride 2/4）。"""

    def __init__(self, channels: int):
        super().__init__()
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dwh = nn.Conv2d(channels, channels, (1, 5), padding=(0, 2), groups=channels, bias=False)
        self.dwv = nn.Conv2d(channels, channels, (5, 1), padding=(2, 0), groups=channels, bias=False)
        self.norm1 = _gn(channels)
        self.act = nn.SiLU(inplace=True)
        self.pw = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            _gn(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.dw3(x) + self.dwh(x) + self.dwv(x)))
        return self.act(x + self.pw(h))


@torch.no_grad()
def compute_prior_distance_field(current_prob: torch.Tensor, steps: int = 8) -> torch.Tensor:
    """零参数、纯 GPU 实时计算有界归一化先验距离场 D_prior ∈ [0, 1]。

    在 stride 4 (1 格 = 4px) 上执行 steps=8 次 3x3 形态学膨胀，覆盖半径 32 原图像素：
    - 0.0: 当前已有标注内部
    - (0, 1): 距已有标注 0~32px 的邻域修边/偏移带
    - 1.0: 远离任何已有标注的纯空白区（整栋漏标区）
    """
    h, w = current_prob.shape[-2:]
    mask_s4 = F.max_pool2d((current_prob >= 0.5).float(), kernel_size=4, stride=4)
    # 累计被膨胀覆盖的步数：内部每步都被覆盖(sum=steps)，远离区始终为0(sum=0)
    cur = mask_s4
    cov_sum = torch.zeros_like(cur)
    for _ in range(steps):
        cov_sum = cov_sum + cur
        cur = F.max_pool2d(cur, kernel_size=3, stride=1, padding=1)
    dist_s4 = 1.0 - (cov_sum / float(steps))
    dist_full = F.interpolate(dist_s4, size=(h, w), mode='bilinear', align_corners=False)
    # 确保当前标注核心内部严格为 0
    dist_full = dist_full * (1.0 - (current_prob >= 0.5).float())
    return dist_full.clamp(0.0, 1.0).to(current_prob.dtype)


class LitePriorPyramid(nn.Module):
    """极轻量多尺度先验编码器（输出 stride 4/8/16/32，各 16 通道）。"""

    def __init__(self, in_channels: int = 3, out_ch: int = 16):
        super().__init__()
        self.out_ch = out_ch
        self.s2 = nn.Sequential(
            nn.Conv2d(in_channels, out_ch, 3, stride=2, padding=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
        )
        self.s4 = DSConvBlock(out_ch, out_ch, stride=2)
        self.s8 = DSConvBlock(out_ch, out_ch, stride=2)
        self.s16 = DSConvBlock(out_ch, out_ch, stride=2)
        self.s32 = DSConvBlock(out_ch, out_ch, stride=2)

    def forward(self, prior_state: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        p2 = self.s2(prior_state)
        p4 = self.s4(p2)
        p8 = self.s8(p4)
        p16 = self.s16(p8)
        p32 = self.s32(p16)
        return p2, [p4, p8, p16, p32]


class LocalShiftCorrelation(nn.Module):
    """零扭曲风险的显式局部多方向偏移相关匹配（stride 4，覆盖 4/12/20px 平移，专治 6-24px 整体偏移）。"""

    # (dy, dx) in stride-4 grid units (1 unit = 4px)
    OFFSETS = (
        (0, 0),
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
        (-3, 0), (3, 0), (0, -3), (0, 3),
        (-3, -3), (-3, 3), (3, -3), (3, 3),
        (-5, 0), (5, 0), (0, -5), (0, 5),
    )

    def __init__(self, out_channels: int = 16):
        super().__init__()
        in_ch = len(self.OFFSETS) * 2
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_channels, 1, bias=False),
            _gn(out_channels),
            nn.SiLU(inplace=True),
        )

    @staticmethod
    def _shift_tensor(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        if dy == 0 and dx == 0:
            return x
        h, w = x.shape[-2:]
        # pad then slice (border/zero pad, pure GPU tensor ops, zero grid_sample overhead)
        pad_t = max(dy, 0)
        pad_b = max(-dy, 0)
        pad_l = max(dx, 0)
        pad_r = max(-dx, 0)
        xp = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode='constant', value=0.0)
        y0 = pad_b
        x0 = pad_r
        return xp[:, :, y0 : y0 + h, x0 : x0 + w]

    def forward(self, rgb_prob_s4: torch.Tensor, cur_s4: torch.Tensor) -> torch.Tensor:
        # 向量化实现：单次 pad + 批量切片 + 单次 42 通道 3x3 池化（与 21 次循环逐比特等价，大幅降低 kernel 启动耗时）
        max_r = 8
        h, w = cur_s4.shape[-2:]
        xp = F.pad(cur_s4, (max_r, max_r, max_r, max_r), mode='constant', value=0.0)
        shifted = torch.cat(
            [xp[:, :, max_r - dy : max_r - dy + h, max_r - dx : max_r - dx + w] for dy, dx in self.OFFSETS],
            dim=1,
        )
        pos_maps = rgb_prob_s4 * shifted
        miss_maps = (1.0 - rgb_prob_s4) * shifted
        feat = F.avg_pool2d(torch.cat([pos_maps, miss_maps], dim=1), kernel_size=3, stride=1, padding=1)
        return self.proj(feat)


class LiteShiftWarpHead(nn.Module):
    """极轻量 2D 偏移场预对齐头（<30K 参数，stride 4 预测平滑位移 (dx, dy) + 门控，可微对齐当前屋顶掩码，专攻 shift 短板）。"""

    def __init__(self, global_dim: int = 64, prior_ch: int = 16, corr_ch: int = 16, max_shift_px: float = 16.0):
        super().__init__()
        self.max_shift_px = float(max_shift_px)
        self.net = nn.Sequential(
            nn.Conv2d(global_dim + prior_ch + corr_ch, 32, 1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            DSConvBlock(32, 32),
            nn.Conv2d(32, 3, 1),  # [dx_raw, dy_raw, warp_gate_logit]
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, 0.0, -2.0]))

    def forward(
        self,
        global_s4: torch.Tensor,
        prior_s4: torch.Tensor,
        corr_feat: torch.Tensor,
        current_prob: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_h, out_w = current_prob.shape[-2:]
        raw = self.net(torch.cat([global_s4, prior_s4, corr_feat], dim=1))
        flow_s4 = self.max_shift_px * torch.tanh(raw[:, :2].float())
        flow_s4 = F.avg_pool2d(flow_s4, kernel_size=3, stride=1, padding=1)
        gate_s4 = torch.sigmoid(raw[:, 2:3].float())

        flow_full = F.interpolate(flow_s4, size=(out_h, out_w), mode='bilinear', align_corners=False)
        gate_full = F.interpolate(gate_s4, size=(out_h, out_w), mode='bilinear', align_corners=False)

        ys = torch.linspace(-1.0, 1.0, out_h, device=current_prob.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, out_w, device=current_prob.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        gx = grid_x.unsqueeze(0) - flow_full[:, 0] * (2.0 / max(out_w - 1, 1))
        gy = grid_y.unsqueeze(0) - flow_full[:, 1] * (2.0 / max(out_h - 1, 1))
        grid = torch.stack([gx, gy], dim=-1)

        warped = F.grid_sample(
            current_prob.float(),
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        )
        aligned = (current_prob.float() + gate_full * (warped - current_prob.float())).clamp(0.0, 1.0)
        return aligned.to(current_prob.dtype), flow_s4, gate_s4


class LiteDySample2x(nn.Module):
    """极轻内容感知 2x 动态采样上采样（ICCV 2023 DySample 轻量版，初始等价双线性，专保 1-2px 建筑锐边）。"""

    def __init__(self, in_ch: int = 16, groups: int = 4, scope: float = 0.25):
        super().__init__()
        self.groups = groups
        self.scope = float(scope)
        self.offset = nn.Conv2d(in_ch, 2 * groups * 4, kernel_size=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, x: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        b, c, h, w = x.shape
        out_h, out_w = out_hw
        if out_h != h * 2 or out_w != w * 2:
            return F.interpolate(x, size=out_hw, mode='bilinear', align_corners=False)
        off = self.offset(x).float() * self.scope  # [B, 2*G*4, H, W]
        off = F.pixel_shuffle(off, 2)  # [B, 2*G, 2H, 2W]
        off = off.view(b, self.groups, 2, out_h, out_w)

        ys = torch.linspace(-1.0, 1.0, out_h, device=x.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, out_w, device=x.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        base_x = gx.view(1, 1, out_h, out_w) + off[:, :, 0] * (2.0 / max(out_w - 1, 1))
        base_y = gy.view(1, 1, out_h, out_w) + off[:, :, 1] * (2.0 / max(out_h - 1, 1))
        grid = torch.stack([base_x, base_y], dim=-1).reshape(b * self.groups, out_h, out_w, 2)
        xg = x.float().reshape(b * self.groups, c // self.groups, h, w)
        out = F.grid_sample(xg, grid, mode='bilinear', padding_mode='border', align_corners=True)
        return out.reshape(b, c, out_h, out_w).to(x.dtype)


class LocalShiftBranch(nn.Module):
    """骨干二：极轻高分局部偏移与细节辅骨干（仅 stride 2/4，~0.28M 参数，专补 VMamba-T 局部边缘与偏移短板）。"""

    def __init__(self, rgb_s2_in: int = 48, global_dim: int = 64, out_s2: int = 32, out_s4: int = 48):
        super().__init__()
        self.out_s2 = out_s2
        self.out_s4 = out_s4

        # 静态 RGB 局部细节提取（放入 encode_rgb 整图仅跑一次并缓存！）
        self.rgb_s2_proj = nn.Sequential(
            nn.Conv2d(rgb_s2_in + 3, out_s2, 3, padding=1, bias=False),
            _gn(out_s2),
            nn.SiLU(inplace=True),
            StripDetailBlock(out_s2),
        )
        self.rgb_s4_down = nn.Sequential(
            DSConvBlock(out_s2, out_s4, stride=2),
            StripDetailBlock(out_s4),
        )

        # 动态先验局部对齐融合（每轮运行，极轻量）
        self.s2_fuse = nn.Sequential(
            nn.Conv2d(out_s2 + 16, out_s2, 1, bias=False),
            _gn(out_s2),
            nn.SiLU(inplace=True),
            StripDetailBlock(out_s2),
        )
        self.shift_corr = LocalShiftCorrelation(out_channels=16)
        self.s4_fuse = nn.Sequential(
            nn.Conv2d(out_s4 + 16 + 16, out_s4, 1, bias=False),
            _gn(out_s4),
            nn.SiLU(inplace=True),
            DSConvBlock(out_s4, out_s4),
        )

        # 双向轻量门控交互（stride 4：全局语义指导局部 + 局部错位反哺全局）
        self.g2l_gate = nn.Sequential(
            nn.Conv2d(global_dim, out_s4, 1, bias=False),
            _gn(out_s4),
            nn.Sigmoid(),
        )
        self.l2g_proj = nn.Sequential(
            nn.Conv2d(out_s4, global_dim, 1, bias=False),
            _gn(global_dim),
            nn.SiLU(inplace=True),
        )
        self.l2g_alpha = nn.Parameter(torch.full((1, global_dim, 1, 1), 0.1))

    def encode_rgb_local(self, raw_rgb: torch.Tensor, stem_s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_s2 = F.avg_pool2d(raw_rgb, kernel_size=2, stride=2)
        if stem_s2.shape[1] > 0:
            inp = torch.cat([stem_s2, rgb_s2], dim=1)
        else:
            inp = rgb_s2
        l_rgb_s2 = self.rgb_s2_proj(inp)
        l_rgb_s4 = self.rgb_s4_down(l_rgb_s2)
        return l_rgb_s2, l_rgb_s4

    def forward_step(
        self,
        l_rgb_s2: torch.Tensor,
        l_rgb_s4: torch.Tensor,
        prior_s2: torch.Tensor,
        prior_s4: torch.Tensor,
        global_s4: torch.Tensor,
        rgb_prob: torch.Tensor,
        current_prob: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. stride 2 细节融合（补齐 1-2px 锐利边界）
        local_s2 = self.s2_fuse(torch.cat([l_rgb_s2, prior_s2], dim=1))

        # 2. stride 4 局部多方向偏移相关匹配 + 双向交互
        rgb_prob_s4 = F.avg_pool2d(rgb_prob, 4, 4)
        cur_s4 = F.avg_pool2d(current_prob, 4, 4)
        corr_feat = self.shift_corr(rgb_prob_s4, cur_s4)
        local_s4 = self.s4_fuse(torch.cat([l_rgb_s4, prior_s4, corr_feat], dim=1))

        # 全局语义门控抑制阴影/侧立面伪边，局部错位特征残差反哺全局 stride 4
        local_s4_guided = local_s4 * (0.5 + self.g2l_gate(global_s4))
        global_s4_enhanced = global_s4 + self.l2g_alpha * self.l2g_proj(local_s4_guided)
        return local_s2, global_s4_enhanced, corr_feat


class LiteConflictFusion(nn.Module):
    """统一低维 D=64 空间下的轻量冲突门控融合（纯影像增强分支在 encode_rgb 中预计算缓存）。"""

    def __init__(self, dim: int = 64, prior_ch: int = 16):
        super().__init__()
        self.img_enh = DSConvBlock(dim, dim)
        self.gate = nn.Sequential(
            nn.Conv2d(dim + prior_ch, 16, 1, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),
        )
        self.prior_v = nn.Sequential(
            nn.Conv2d(dim + prior_ch, dim, 1, bias=False),
            _gn(dim),
            nn.SiLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

    def precompute_img(self, img_proj_feat: torch.Tensor) -> torch.Tensor:
        return self.img_enh(img_proj_feat)

    def forward(
        self,
        img_proj_feat: torch.Tensor,
        img_enh_cached: torch.Tensor,
        prior_feat: torch.Tensor,
    ) -> torch.Tensor:
        cat = torch.cat([img_proj_feat, prior_feat], dim=1)
        conflict = self.gate(cat)
        prior_fused = self.prior_v(cat)
        mixed = conflict * img_enh_cached + (1.0 - conflict) * prior_fused
        return img_proj_feat + self.alpha * mixed


class UnifiedLiteNeckDecoder(nn.Module):
    """统一 D=64 共享语义投影 + 轻量 FPN 解码 + 可选双骨干 stride 2 细节融合（非主干计算直砍 96%）。"""

    def __init__(
        self,
        stage_channels: tuple[int, int, int, int] = (96, 192, 384, 768),
        dim: int = 64,
        prior_ch: int = 16,
        use_local_s2_skip: bool = False,
        local_s2_ch: int = 32,
        use_dysample_s1: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.use_local_s2_skip = bool(use_local_s2_skip)
        self.use_dysample_s1 = bool(use_dysample_s1)

        # 一次性 1x1 投影至统一轻量宽度 D
        self.img_projs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, dim, 1, bias=False), _gn(dim), nn.SiLU(inplace=True))
            for c in stage_channels
        ])

        # 纯影像语义头（复用 D 维投影，仅算 1 次）
        self.rgb_head = nn.Sequential(
            nn.Conv2d(dim * 4, 32, 1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            DSConvBlock(32, 16),
            nn.Conv2d(16, 1, 1),
        )

        # 4 尺度轻量冲突门控融合
        self.fusions = nn.ModuleList([LiteConflictFusion(dim, prior_ch) for _ in range(4)])

        # 轻量 FPN 自顶向下平滑
        self.fpn_smooth = nn.ModuleList([DSConvBlock(dim, dim) for _ in range(3)])
        self.dec_s4_fuse = nn.Sequential(
            nn.Conv2d(dim * 4, dim, 1, bias=False),
            _gn(dim),
            nn.SiLU(inplace=True),
            DSConvBlock(dim, 32),
        )

        # Stride 4 -> Stride 2 (-> Full) 轻量细节恢复
        if self.use_local_s2_skip:
            self.s2_merge = nn.Sequential(
                nn.Conv2d(32 + local_s2_ch, 24, 1, bias=False),
                _gn(24),
                nn.SiLU(inplace=True),
                DSConvBlock(24, 16),
            )
        else:
            self.s2_merge = nn.Sequential(
                nn.Conv2d(32, 16, 1, bias=False),
                _gn(16),
                nn.SiLU(inplace=True),
            )
        if self.use_dysample_s1:
            self.dysample_2x = LiteDySample2x(in_ch=16, groups=4, scope=0.25)
            self.s1_edge_branch = nn.Sequential(
                nn.Conv2d(4, 8, 1, bias=False),
                _gn(8),
                nn.SiLU(inplace=True),
                nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False),
                _gn(8),
                nn.SiLU(inplace=True),
                nn.Conv2d(8, 16, 1),
            )
            nn.init.zeros_(self.s1_edge_branch[-1].weight)
            nn.init.zeros_(self.s1_edge_branch[-1].bias)
        else:
            self.dysample_2x = None
            self.s1_edge_branch = None

    def encode_shared_pyramid(
        self, feats_s4_to_s32: list[torch.Tensor], out_hw: tuple[int, int]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        proj_feats = [p(f) for p, f in zip(self.img_projs, feats_s4_to_s32)]
        enh_cached = [fus.precompute_img(pf) for fus, pf in zip(self.fusions, proj_feats)]
        s4_hw = proj_feats[0].shape[-2:]
        up = [proj_feats[0]] + [
            F.interpolate(pf, size=s4_hw, mode='bilinear', align_corners=False) for pf in proj_feats[1:]
        ]
        rgb_logits_s4 = self.rgb_head(torch.cat(up, dim=1))
        rgb_logits = F.interpolate(rgb_logits_s4, size=out_hw, mode='bilinear', align_corners=False)
        return proj_feats, enh_cached, rgb_logits

    def decode(
        self,
        proj_feats: list[torch.Tensor],
        enh_cached: list[torch.Tensor],
        prior_feats_s4_to_s32: list[torch.Tensor],
        out_hw: tuple[int, int],
        local_s2: torch.Tensor | None = None,
        raw_rgb_full: torch.Tensor | None = None,
        current_full: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = [
            fus(pf, ec, pr)
            for fus, pf, ec, pr in zip(self.fusions, proj_feats, enh_cached, prior_feats_s4_to_s32)
        ]
        # Top-down FPN (s32 -> s16 -> s8 -> s4)
        x = fused[3]
        pyr = [x]
        for idx in (2, 1, 0):
            x = self.fpn_smooth[idx](
                fused[idx] + F.interpolate(x, size=fused[idx].shape[-2:], mode='bilinear', align_corners=False)
            )
            pyr.append(x)
        pyr = pyr[::-1]  # [s4, s8, s16, s32]
        s4_hw = pyr[0].shape[-2:]
        dec_s4 = self.dec_s4_fuse(
            torch.cat(
                [pyr[0]] + [F.interpolate(p, size=s4_hw, mode='bilinear', align_corners=False) for p in pyr[1:]],
                dim=1,
            )
        )  # [B, 32, H/4, W/4]

        if self.use_local_s2_skip and local_s2 is not None:
            dec_s2 = F.interpolate(dec_s4, size=local_s2.shape[-2:], mode='bilinear', align_corners=False)
            dec_s2 = self.s2_merge(torch.cat([dec_s2, local_s2], dim=1))  # [B, 16, H/2, W/2]
            if self.dysample_2x is not None:
                dec_full = self.dysample_2x(dec_s2, out_hw)
            else:
                dec_full = F.interpolate(dec_s2, size=out_hw, mode='bilinear', align_corners=False)
        else:
            dec_s4_16 = self.s2_merge(dec_s4)  # [B, 16, H/4, W/4]
            dec_full = F.interpolate(dec_s4_16, size=out_hw, mode='bilinear', align_corners=False)
        if self.s1_edge_branch is not None and raw_rgb_full is not None and current_full is not None:
            dec_full = dec_full + self.s1_edge_branch(torch.cat([raw_rgb_full, current_full], dim=1))
        return dec_s4, dec_full


class LiteMultiScaleAcceptHead(nn.Module):
    """重构轻量化多尺度接受头：s4/s8/s16 低分汇聚 + 全分辨率纯 1x1 判别（78.8G -> ~1.8 GMACs/轮）。"""

    def __init__(
        self,
        img_dim: int = 64,
        dec_s4_ch: int = 32,
        extra_scalar_ch: int = 0,
        use_o4_geo_accept: bool = False,
    ):
        super().__init__()
        self.use_o4_geo_accept = bool(use_o4_geo_accept)
        self.b_s4 = nn.Sequential(
            nn.Conv2d(img_dim + dec_s4_ch + 3, 32, 1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            DSConvBlock(32, 16),
        )
        self.b_s8 = nn.Sequential(
            nn.Conv2d(img_dim + 3, 16, 1, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
        )
        self.b_s16 = nn.Sequential(
            nn.Conv2d(img_dim + 3, 16, 1, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
        )
        self.fuse_s4 = nn.Sequential(
            nn.Conv2d(48, 16, 1, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
            DSConvBlock(16, 16),
        )
        # 全分辨率末端仅做极轻量 1x1 卷积（无全图 3x3 黑洞）
        geo_ch = 3 if self.use_o4_geo_accept else 0
        in_full = 16 + 7 + geo_ch + extra_scalar_ch  # 16 + [cur, cand, delta, hist, rgb_prob, is_add, is_erase] + geo + extras
        self.classifier = nn.Sequential(
            nn.Conv2d(in_full, 24, 1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 6, 1),  # 2 actions (add, erase) x 3 outcomes (repair, damage, neutral)
        )

    def forward(
        self,
        dec_s4: torch.Tensor,
        proj_s4: torch.Tensor,
        proj_s8: torch.Tensor,
        proj_s16: torch.Tensor,
        rgb_prob: torch.Tensor,
        current: torch.Tensor,
        candidate: torch.Tensor,
        history: torch.Tensor,
        extra_full: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_hw = current.shape[-2:]
        s4_hw = proj_s4.shape[-2:]
        delta = candidate - current

        def _mask_tri(stride: int) -> torch.Tensor:
            c = F.avg_pool2d(current, stride, stride)
            d = F.avg_pool2d(candidate, stride, stride)
            return torch.cat([c, d, d - c], dim=1)

        f4 = self.b_s4(torch.cat([proj_s4, dec_s4, _mask_tri(4)], dim=1))
        f8 = F.interpolate(self.b_s8(torch.cat([proj_s8, _mask_tri(8)], dim=1)), size=s4_hw, mode='bilinear', align_corners=False)
        f16 = F.interpolate(self.b_s16(torch.cat([proj_s16, _mask_tri(16)], dim=1)), size=s4_hw, mode='bilinear', align_corners=False)
        ctx_full = F.interpolate(self.fuse_s4(torch.cat([f4, f8, f16], dim=1)), size=out_hw, mode='bilinear', align_corners=False)

        scalars = [
            current,
            candidate,
            delta,
            history,
            rgb_prob,
            (delta > 0).to(current.dtype),
            (delta < 0).to(current.dtype),
        ]
        if self.use_o4_geo_accept:
            edit_mag = delta.abs()
            local_edit_density = F.avg_pool2d(edit_mag, kernel_size=7, stride=1, padding=3)
            dil = F.max_pool2d(current, kernel_size=5, stride=1, padding=2)
            ero = -F.max_pool2d(-current, kernel_size=5, stride=1, padding=2)
            prior_edge_band = (dil - ero).clamp(0.0, 1.0)
            scalars.extend([edit_mag, local_edit_density, prior_edge_band])
        if extra_full is not None:
            scalars.append(extra_full)
        both = self.classifier(torch.cat([ctx_full, *scalars], dim=1)).reshape(len(current), 2, 3, *out_hw)
        action = (delta < 0).long()
        return both.gather(1, action.unsqueeze(2).expand(-1, -1, 3, -1, -1)).squeeze(1)


class SemanticCenterAndFeatureGradHead(nn.Module):
    """O2-FG 模块：零参数深层语义特征变化域（盆壁）+ 轻量实例屋顶中心峰头（盆底）。"""

    def __init__(self, img_dim: int = 64):
        super().__init__()
        self.center_head = nn.Sequential(
            DSConvBlock(img_dim, 24),
            nn.Conv2d(24, 1, 1),
        )

    @staticmethod
    def compute_semantic_feature_gradient(feat_s4: torch.Tensor) -> torch.Tensor:
        """零参数 4 邻域 L2 归一化语义余弦变化域 G_sem ∈ [0, 1]（双坡顶/阴影内平滑，屋顶-立面边跃变）。"""
        f = F.normalize(feat_s4.float(), p=2, dim=1, eps=1e-6)
        fp = F.pad(f, (1, 1, 1, 1), mode='replicate')
        sim_l = (f * fp[:, :, 1:-1, :-2]).sum(dim=1, keepdim=True)
        sim_r = (f * fp[:, :, 1:-1, 2:]).sum(dim=1, keepdim=True)
        sim_t = (f * fp[:, :, :-2, 1:-1]).sum(dim=1, keepdim=True)
        sim_b = (f * fp[:, :, 2:, 1:-1]).sum(dim=1, keepdim=True)
        # 取最大余弦跃变作为闭合“盆壁”响应
        grad = 0.5 * (1.0 - torch.minimum(torch.minimum(sim_l, sim_r), torch.minimum(sim_t, sim_b)))
        return grad.clamp(0.0, 1.0).to(feat_s4.dtype)

    def forward(self, proj_s4: torch.Tensor, out_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        center_s4 = torch.sigmoid(self.center_head(proj_s4))
        fg_s4 = self.compute_semantic_feature_gradient(proj_s4)
        center_full = F.interpolate(center_s4, size=out_hw, mode='bilinear', align_corners=False)
        fg_full = F.interpolate(fg_s4, size=out_hw, mode='bilinear', align_corners=False)
        return center_full, fg_full


class PurifiedMultiPrototypeMatcher(nn.Module):
    """O3 模块：借鉴 UNICL-SAM (CVPR25) 与 Self-Support (ECCV22) 的噪声净化轻量多原型图内上下文匹配。

    在共享 stride 4 (D=64) 语义特征上提取：
    - K=4 个净化图内屋顶正原型（腐蚀核心 × 纯影像置信度）+ 面积置信门控回退至全局可学习原型库；
    - 2 个外扩环带硬负原型（侧立面/道路/阴影）；
    输出 [max_pos_sim, max_neg_sim, margin] 三通道轻量上下文相似度图。
    """

    def __init__(self, img_dim: int = 64, proto_dim: int = 32, num_pos: int = 4, num_neg: int = 2, proto_dropout: float = 0.15):
        super().__init__()
        self.proto_dim = proto_dim
        self.num_pos = num_pos
        self.num_neg = num_neg
        self.proto_dropout = float(proto_dropout)

        self.embed = nn.Conv2d(img_dim, proto_dim, 1, bias=False)
        self.pos_slots = nn.Parameter(torch.randn(num_pos, proto_dim) * 0.05)
        self.neg_slots = nn.Parameter(torch.randn(num_neg, proto_dim) * 0.05)
        self.global_pos = nn.Parameter(torch.randn(num_pos, proto_dim) * 0.05)
        self.global_neg = nn.Parameter(torch.randn(num_neg, proto_dim) * 0.05)
        self.temp = nn.Parameter(torch.tensor(8.0))

    def encode_embed(self, proj_s4: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.embed(proj_s4).float(), p=2, dim=1, eps=1e-6)

    def forward(
        self,
        emb_s4: torch.Tensor,
        rgb_prob: torch.Tensor,
        current_prob: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> torch.Tensor:
        b, c, h, w = emb_s4.shape
        rgb_s4 = F.avg_pool2d(rgb_prob.float(), 4, 4)
        cur_s4 = F.avg_pool2d(current_prob.float(), 4, 4)
        cur_bin = (cur_s4 >= 0.5).float()

        # 1. 净化正支撑权重：腐蚀核心（去偏移毛边）× 纯影像屋顶置信度
        eroded = 1.0 - F.max_pool2d(1.0 - cur_bin, kernel_size=3, stride=1, padding=1)
        pos_w = (eroded * rgb_s4).view(b, 1, h * w)  # [B, 1, N]

        # 2. 外扩环带硬负支撑权重：紧邻已标屋顶外圈（半径 12px）且纯影像屋顶概率低（侧立面/道路/阴影）
        dilated = F.max_pool2d(cur_bin, kernel_size=7, stride=1, padding=3)
        ring = (dilated - cur_bin).clamp(0.0, 1.0)
        neg_w = (ring * (1.0 - rgb_s4)).view(b, 1, h * w)

        emb_flat = emb_s4.view(b, c, h * w)  # [B, C, N]
        g_pos = F.normalize(self.global_pos.float(), p=2, dim=-1).unsqueeze(0).expand(b, -1, -1)  # [B, Kp, C]
        g_neg = F.normalize(self.global_neg.float(), p=2, dim=-1).unsqueeze(0).expand(b, -1, -1)  # [B, Kn, C]
        p_slots = F.normalize(self.pos_slots.float(), p=2, dim=-1)
        n_slots = F.normalize(self.neg_slots.float(), p=2, dim=-1)

        # 软槽位分配聚合多原型（防单一均值坍塌）
        scale = self.temp.float().clamp(2.0, 20.0)
        pos_assign = torch.softmax(torch.einsum('kc,bcn->bkn', p_slots, emb_flat) * scale, dim=1) * pos_w
        pos_mass = pos_assign.sum(dim=-1, keepdim=True)  # [B, Kp, 1]
        pos_local = F.normalize(torch.einsum('bkn,bcn->bkc', pos_assign, emb_flat), p=2, dim=-1, eps=1e-6)
        pos_conf = pos_mass / (pos_mass + 16.0)  # 面积置信门控

        neg_assign = torch.softmax(torch.einsum('kc,bcn->bkn', n_slots, emb_flat) * scale, dim=1) * neg_w
        neg_mass = neg_assign.sum(dim=-1, keepdim=True)
        neg_local = F.normalize(torch.einsum('bkn,bcn->bkc', neg_assign, emb_flat), p=2, dim=-1, eps=1e-6)
        neg_conf = neg_mass / (neg_mass + 16.0)

        # 训练期轻量 Prototype Dropout，防止极稀疏/全漏标图退化
        if self.training and self.proto_dropout > 0.0:
            drop_mask = (torch.rand((b, 1, 1), device=emb_s4.device) >= self.proto_dropout).float()
            pos_conf = pos_conf * drop_mask
            neg_conf = neg_conf * drop_mask

        pos_proto = F.normalize(pos_conf * pos_local + (1.0 - pos_conf) * g_pos, p=2, dim=-1, eps=1e-6)
        neg_proto = F.normalize(neg_conf * neg_local + (1.0 - neg_conf) * g_neg, p=2, dim=-1, eps=1e-6)

        # 逐像素最大正/负余弦相似度与相对边距
        pos_sim = torch.einsum('bkc,bcn->bkn', pos_proto, emb_flat).max(dim=1).values.view(b, 1, h, w)
        neg_sim = torch.einsum('bkc,bcn->bkn', neg_proto, emb_flat).max(dim=1).values.view(b, 1, h, w)
        margin = pos_sim - neg_sim
        maps_s4 = torch.cat([pos_sim, neg_sim, margin], dim=1)
        return F.interpolate(maps_s4, size=out_hw, mode='bilinear', align_corners=False).to(current_prob.dtype)
