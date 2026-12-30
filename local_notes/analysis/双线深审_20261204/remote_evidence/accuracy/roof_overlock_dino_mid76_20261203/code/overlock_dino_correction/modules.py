"""OverLoCK-T + DINOv3 高精度屋顶纠错的 5 个可独立消融原子模块（O1 / O2 / O3 / H1 / O4）。

设计原则：
1. 每个模块均可独立开关，支持严格单模块逐个叠加消融（E1 -> E6）；
2. O1/O2/O3 漏标发现与新建通路不前置保守防御/负偏置限制，先充分释放整栋漏标召回上限；
3. O4 动作解耦接受头将 add 拆为 add_refine（邻域修补）与 add_birth（空白区新建）分别学习与校准。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _gn(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def compute_prior_distance_field(current_prob: torch.Tensor, max_dist_px: int = 32) -> torch.Tensor:
    """纯张量高效计算空白像素到最近已有屋顶标注的截断归一化连续距离场 D_prior in [0, 1]。

    - 已有标注内部（current_prob >= 0.5）：D_prior = 0；
    - 已有标注边界外 1..max_dist_px：单调平滑递增至 1；
    - 远离已有标注的空白区（> max_dist_px）：D_prior = 1；
    - 全空白图（无任何已标屋顶）：全图返回 1.0。
    推理期 100% 仅由输入标注计算，零参考泄露、零参数、GPU 上单次毫秒级完成。
    """
    fg = (current_prob >= 0.5).to(current_prob.dtype)
    # 若某样本全空，距离场直接饱和为 1.0
    has_fg = (fg.flatten(1).sum(dim=1, keepdim=True) > 0).view(-1, 1, 1, 1)

    # 通过多半径膨胀累计得到平滑单调递增距离场（8 个等比/分层半径覆盖 1..32px）
    radii = (1, 2, 4, 6, 9, 13, 19, max_dist_px)
    outside_acc = torch.zeros_like(fg)
    for r in radii:
        k = 2 * r + 1
        dil = F.max_pool2d(fg, kernel_size=k, stride=1, padding=r)
        outside_acc = outside_acc + (1.0 - dil)
    dist = outside_acc / float(len(radii))
    dist = dist * (1.0 - fg)
    return torch.where(has_fg, dist, torch.ones_like(dist))


class ShallowDetailStem(nn.Module):
    """H1: 高分浅层 stride 2 细节旁路（填补 OverLoCK-T 缺失的 stride 2 特征，专攻偏移与 2px 边界）。"""

    def __init__(self, out_channels: int = 32):
        super().__init__()
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, out_channels, 3, stride=2, padding=1, bias=False),
            _gn(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False),
            _gn(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, norm_rgb: torch.Tensor) -> torch.Tensor:
        return self.net(norm_rgb)


class InstanceCenterHead(nn.Module):
    """O2: 四尺度 FPN 逐实例屋顶内距离/中心峰辅助头（边缘 0 -> 屋顶芯 1）。

    利用 BONAI 公开训练集自带单栋屋顶实例多边形生成逐实例内距离真值，
    在纯影像多尺度特征上预测屋顶芯热度图，用于切开密集紧邻漏标建筑并约束完整屋顶形态。
    """

    def __init__(self, stage_channels: tuple[int, int, int, int], fpn_dim: int = 48):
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


class DinoPrototypeMatcher(nn.Module):
    """O3: DINOv3 原生语义特征空间的净化多原型图内上下文匹配模块。

    - 正原型 (K=6 槽位): 用净化权重 erode(M_in) * p_rgb * (1 - conflict) 过滤偏移/噪声边缘，
      通过 Masked Cross-Attention 聚类本图多风格屋顶原型；
    - 硬负原型 (M=4 槽位): 从已标屋顶外扩环带 (2-12px) 提取侧立面/阴影/周边硬负原型；
    - 输出双通道相似度图 [正负边距相似度 S_proto, 最大正相似度 S_pos]，直接喂给 BirthHead。
    """

    def __init__(
        self,
        feat_dim: int = 384,
        proj_dim: int = 128,
        num_pos_protos: int = 6,
        num_neg_protos: int = 4,
    ):
        super().__init__()
        self.proj_dim = proj_dim
        self.num_pos = num_pos_protos
        self.num_neg = num_neg_protos

        self.feat_proj = nn.Sequential(
            nn.Conv2d(feat_dim, proj_dim, 1, bias=False),
            _gn(proj_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(proj_dim, proj_dim, 1, bias=True),
        )
        # 可学习多风格正/负原型槽位 Query（同时兼作极空图时的全局先验回退原型）
        self.pos_queries = nn.Parameter(torch.randn(1, num_pos_protos, proj_dim) * 0.05)
        self.neg_queries = nn.Parameter(torch.randn(1, num_neg_protos, proj_dim) * 0.05)
        self.scale = proj_dim ** -0.5

    def _extract_weighted_prototypes(
        self,
        feat_flat: torch.Tensor,
        weights: torch.Tensor,
        queries: torch.Tensor,
        area_tau: float = 4.0,
    ) -> torch.Tensor:
        """基于加权 Masked Cross-Attention 提取多槽位归一化原型，并按有效面积平滑回退全局原型。"""
        b, n, d = feat_flat.shape
        q = F.normalize(queries.expand(b, -1, -1), dim=-1, eps=1e-6)  # (B, K, D)
        sim = torch.bmm(q, feat_flat.transpose(1, 2)) * (1.0 / max(self.scale, 1e-4))  # (B, K, N)
        # 在特征空间里对高权重区域做软聚类聚合
        w_log = torch.log(weights.clamp_min(1e-6)).unsqueeze(1)  # (B, 1, N)
        attn = torch.softmax(sim + w_log, dim=-1)  # (B, K, N)
        dyn_proto = F.normalize(torch.bmm(attn, feat_flat), dim=-1, eps=1e-6)  # (B, K, D)

        area = weights.sum(dim=1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)
        alpha = area / (area + area_tau)
        merged = alpha * dyn_proto + (1.0 - alpha) * q
        return F.normalize(merged, dim=-1, eps=1e-6)

    def forward(
        self,
        dino_norm_s16: torch.Tensor,
        current_prob: torch.Tensor,
        rgb_prob: torch.Tensor,
        conflict_map_s16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_hw = current_prob.shape[-2:]
        s16_hw = dino_norm_s16.shape[-2:]

        # 残差投影保持 DINO 原生余弦结构同时适配遥感屋顶判别
        f = self.feat_proj(dino_norm_s16)
        with torch.amp.autocast(device_type=f.device.type, enabled=False):
            f_norm = F.normalize(f.float(), dim=1, eps=1e-6)  # (B, D, h, w)
            b, d, h, w = f_norm.shape
            feat_flat = f_norm.flatten(2).transpose(1, 2)  # (B, N, D)

            with torch.no_grad():
                fg = (current_prob >= 0.5).float()
                # 腐蚀 2px 剔除偏移边缘，仅保留高置信内部核心
                eroded = 1.0 - F.max_pool2d(1.0 - fg, kernel_size=5, stride=1, padding=2)
                # 若建筑过小腐蚀后全空，回退到原始 fg 防止丢样本
                has_eroded = (eroded.flatten(1).sum(dim=1, keepdim=True) > 16.0).view(-1, 1, 1, 1)
                core = torch.where(has_eroded, eroded, fg)

                # 局部外扩环带 (2..12px)，集中覆盖侧立面/阴影/周边硬负例
                dil_outer = F.max_pool2d(fg, kernel_size=25, stride=1, padding=12)
                dil_inner = F.max_pool2d(fg, kernel_size=5, stride=1, padding=2)
                ring = (dil_outer - dil_inner).clamp(0.0, 1.0)

                core_s16 = F.adaptive_avg_pool2d(core, s16_hw)
                ring_s16 = F.adaptive_avg_pool2d(ring, s16_hw)
                rgb_s16 = F.adaptive_avg_pool2d(rgb_prob.float(), s16_hw)

                if conflict_map_s16 is not None:
                    conf_s16 = F.interpolate(conflict_map_s16.float(), size=s16_hw, mode='bilinear', align_corners=False)
                    clean_factor = (1.0 - conf_s16).clamp(0.1, 1.0)
                else:
                    clean_factor = torch.ones_like(core_s16)

                pos_w = (core_s16 * (0.25 + 0.75 * rgb_s16) * clean_factor).flatten(1)
                neg_w = (ring_s16 * (1.0 - 0.75 * rgb_s16)).flatten(1)

            pos_protos = self._extract_weighted_prototypes(feat_flat, pos_w, self.pos_queries.float(), area_tau=3.0)
            neg_protos = self._extract_weighted_prototypes(feat_flat, neg_w, self.neg_queries.float(), area_tau=3.0)

            # (B, N, K) -> max over K
            pos_sim = torch.bmm(feat_flat, pos_protos.transpose(1, 2)).max(dim=-1).values.reshape(b, 1, h, w)
            neg_sim = torch.bmm(feat_flat, neg_protos.transpose(1, 2)).max(dim=-1).values.reshape(b, 1, h, w)
            margin_sim = pos_sim - neg_sim

            proto_map = torch.cat([margin_sim, pos_sim], dim=1)
            proto_up = F.interpolate(proto_map, size=out_hw, mode='bilinear', align_corners=False)
        return proto_up.to(current_prob.dtype)


class DecoupledBirthHead(nn.Module):
    """O1: 空白区解耦新建通路（无 -3.89 负偏置与前置防御限制，全力释放整栋漏标召回）。"""

    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 24, 3, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )
        # 温和零偏置初始化，不对漏标通路设负偏置压制
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, birth_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(birth_in)
        prob = torch.sigmoid(logits)
        return logits, prob


class _ScaleAcceptBranch(nn.Module):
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
        return self.fuse(torch.cat([self.img_proj(img_feat), self.mask_embed(mask_in)], dim=1))


class DecoupledActionAcceptHead(nn.Module):
    """三尺度非线性影像-掩膜差分接受头，支持经典 2 动作或 O4 动作解耦 (add_refine / add_birth / erase)。"""

    def __init__(
        self,
        dec_channels: int,
        img_c2: int,
        img_c3: int,
        img_c4: int,
        extra_channels: int = 0,
        decouple_birth_action: bool = False,
        birth_dist_threshold: float = 0.25,
    ):
        super().__init__()
        self.decouple_birth_action = bool(decouple_birth_action)
        self.birth_dist_threshold = float(birth_dist_threshold)
        self.num_actions = 3 if self.decouple_birth_action else 2

        self.branch_s2 = _ScaleAcceptBranch(img_c2, out_channels=24)
        self.branch_s3 = _ScaleAcceptBranch(img_c3, out_channels=24)
        self.branch_s4 = _ScaleAcceptBranch(img_c4, out_channels=24)

        in_ch = dec_channels + 24 * 3 + 1 + 6 + extra_channels
        self.classifier = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, self.num_actions * 3, 1),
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
        extra_maps: list[torch.Tensor] | None = None,
        dist_prior: torch.Tensor | None = None,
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
        parts = [dec_feat, f2_up, f3_up, f4_up, rgb_prob, scalars]
        if extra_maps:
            parts.extend(extra_maps)
        combined = torch.cat(parts, dim=1)
        all_logits = self.classifier(combined).reshape(len(current), self.num_actions, 3, *out_hw)

        if self.decouple_birth_action:
            if dist_prior is None:
                dist_prior = compute_prior_distance_field(current)
            # 0: add_refine (delta >= 0 且紧邻已有标注)
            # 1: add_birth  (delta >= 0 且位于远离已有标注的空白区)
            # 2: erase      (delta < 0)
            is_erase = delta < 0
            is_birth = (~is_erase) & (dist_prior >= self.birth_dist_threshold)
            action = torch.where(is_erase, 2, torch.where(is_birth, 1, 0)).long()
        else:
            action = (delta < 0).long()

        return all_logits.gather(1, action.unsqueeze(2).expand(-1, -1, 3, -1, -1)).squeeze(1)
