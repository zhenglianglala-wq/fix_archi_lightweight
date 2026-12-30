"""RoofPeel-BoxSDF 跨范式屋顶标注纠错核心架构（X1 -> X2 -> X3 -> X4 严格单模块递增）。

融合用户两大原创核心思路与可微频域相位相关增强，严格轻量化（~16.0M 推理参数）且 100% 无参考推理：
- X1 (roofpeel_x1_peel_recover):
    ① 两层软背景剥离 (TwoLayerSoftBackgroundPeeler)：
       - 浅层易背景剥离 w1（保留 25% 残差底线，严禁硬截断导致漏标梯度断流）
       - 深层硬负例背景剥离 w2（仅用二值屋顶标注在线挖掘 H={(1-Y)&(p1>0.25)}，强力剥离侧立面/阴影/操场）
    ② 全图自监督找回误剥/漏标建筑 (BlankRoofRecoveryHead)：
       - 训练期随机抹除整栋屋顶强制找回；
       - 推理期仅提出空白区粗框候选，经图内 O3 范例原型余弦相似度对象级裁决，严禁无门控逐像素软并集！
- X2 (roofpeel_x2_box_phasecorr):
    ③ 已有框 2.5x 外扩 (min_side>=128px) + 可微 2D FFT 相位相关刚性锁位 (DifferentiablePhaseCorr2D)
       + 三通道邻居消歧条件 [target_mask, center_gauss, other_neighbors_mask]
       + 整图全局特征 ROIAlign 与原生 s1/s2 局部高分细节融合 -> 收缩至 1.25x 紧致框。
- X3 (roofpeel_x3_full_boxsdf):
    ④ 1.25x 紧致框原分辨率截断有符号距离场轮廓校准 (TightBoxTruncatedSDFHead)：
       - 在轮廓 ±16px 窄带预测归一化截断 SDF phi ∈ [-1, 1]（内部>0、边界=0、外部<0）；
       - 窄带 Smooth-L1 + 零等值线软 IoU sigmoid(10*phi) + Eikonal 梯度正则 + 对象级质量接受门控；
       - 无冲突单实例拼回画布（自身清除带排除邻居区 + 实例最大并集），严格保护 clean >= 98%。
- X4 (roofpeel_x4_phys3d_distill):
    ⑤ BONAI 原生 3D 屋顶-地基偏移矢量 + 纯立面负类物理辅助监督 + 精度线 e6_o4_accept 软标签蒸馏（推理 0 新增开销）。
"""
from __future__ import annotations

import math
try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from .branches import _roi_align_pure_torch
from .model import (
    DEFAULT_ACCEPT_RULE,
    GLLightMambaCorrector,
    accept_permission,
    pad_to_multiple,
    unpad_tensor,
)
from .modules import DSConvBlock, _gn, prob_to_logit


# =============================================================================
# 工具函数：快速 s4 连通域提取、精准像素级截断 SDF 与 ROI 画布无冲突拼回
# =============================================================================

def _extract_instances_s4(mask_s4_np: np.ndarray, max_instances: int = 36, min_area_s4: int = 2) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]]:
    """在 stride 4 分辨率上提取独立屋顶连通域，返回 (labels_s4, [(iid, x0, y0, x1, y1), ...])（坐标为 s4 网格）。"""
    h, w = mask_s4_np.shape
    if cv2 is not None:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_s4_np.astype(np.uint8), connectivity=8)
        if num_labels <= 1:
            return labels.astype(np.int32), []
        items = []
        for iid in range(1, num_labels):
            area = int(stats[iid, cv2.CC_STAT_AREA])
            if area < min_area_s4:
                continue
            x0 = int(stats[iid, cv2.CC_STAT_LEFT])
            y0 = int(stats[iid, cv2.CC_STAT_TOP])
            bw = int(stats[iid, cv2.CC_STAT_WIDTH])
            bh = int(stats[iid, cv2.CC_STAT_HEIGHT])
            items.append((area, iid, x0, y0, min(w, x0 + bw), min(h, y0 + bh)))
        items.sort(key=lambda t: t[0], reverse=True)
        return labels.astype(np.int32), [(iid, x0, y0, x1, y1) for _, iid, x0, y0, x1, y1 in items[:max_instances]]

    labels, n_cc = ndi.label(mask_s4_np > 0)
    if n_cc <= 0:
        return labels.astype(np.int32), []
    slices = ndi.find_objects(labels)
    items = []
    for iid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        area = int((labels[sl] == iid).sum())
        if area < min_area_s4:
            continue
        y0, y1 = int(sl[0].start), int(sl[0].stop)
        x0, x1 = int(sl[1].start), int(sl[1].stop)
        items.append((area, iid, x0, y0, x1, y1))
    items.sort(key=lambda t: t[0], reverse=True)
    return labels.astype(np.int32), [(iid, x0, y0, x1, y1) for _, iid, x0, y0, x1, y1 in items[:max_instances]]


def compute_truncated_sdf_np(mask_bin: np.ndarray, trunc_px: float = 16.0, px_per_grid: float = 1.0) -> np.ndarray:
    """计算归一化截断有符号距离场 phi ∈ [-1, 1]（内部 > 0，轮廓 = 0，外部 < 0，截断半径 ±trunc_px 原图像素）。"""
    m = (mask_bin > 0.5).astype(np.uint8)
    if m.max() == 0:
        return np.full(m.shape, -1.0, dtype=np.float32)
    if m.min() == 1:
        return np.full(m.shape, 1.0, dtype=np.float32)
    if cv2 is not None:
        dist_in = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        dist_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    else:
        dist_in = ndi.distance_transform_edt(m > 0).astype(np.float32)
        dist_out = ndi.distance_transform_edt(m == 0).astype(np.float32)
    # 边界中心偏置 0.5 格，使 0 等值线精准落在前景/背景像素交界处
    signed_grid = np.where(m > 0, dist_in - 0.5, -(dist_out - 0.5))
    signed_px = signed_grid * float(max(px_per_grid, 1e-3))
    return np.clip(signed_px / float(max(trunc_px, 1.0)), -1.0, 1.0).astype(np.float32)


def _boxes_px_to_norm(boxes_px: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """将像素框 [N, 4] (x0, y0, x1, y1) 转换为 grid_sample 归一化框 [-1, 1]。"""
    x0 = (boxes_px[:, 0] / max(w - 1, 1)) * 2.0 - 1.0
    y0 = (boxes_px[:, 1] / max(h - 1, 1)) * 2.0 - 1.0
    x1 = (boxes_px[:, 2] / max(w - 1, 1)) * 2.0 - 1.0
    y1 = (boxes_px[:, 3] / max(h - 1, 1)) * 2.0 - 1.0
    return torch.stack([x0, y0, x1, y1], dim=-1)


def _expand_square_box(x0: float, y0: float, x1: float, y1: float, scale: float, min_side: float, h: int, w: int) -> list[float]:
    """按中心外扩为等比例正方形框（保证 2D FFT 相位相关与 SDF 距离在 x/y 方向各向同性）。"""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    side = max(max(x1 - x0, y1 - y0) * scale, min_side)
    side = min(side, float(min(h, w)))
    half = 0.5 * side
    nx0 = float(np.clip(cx - half, 0.0, max(0.0, w - side)))
    ny0 = float(np.clip(cy - half, 0.0, max(0.0, h - side)))
    nx1 = min(float(w - 1), nx0 + side)
    ny1 = min(float(h - 1), ny0 + side)
    return [nx0, ny0, max(nx0 + 4.0, nx1), max(ny0 + 4.0, ny1)]


# =============================================================================
# 模块 1 (X1): 两层软背景剥离 (TwoLayerSoftBackgroundPeeler)
# =============================================================================

class TwoLayerSoftBackgroundPeeler(nn.Module):
    """两层软背景剥离模块（100% 仅需二值屋顶标注，严禁硬截断）。

    - Layer 1 (浅层易背景剥离): 基于 s2 颜色纹理 + s4 特征预测 w1 ∈ (0,1)，按 (0.25 + 0.75*w1) 软衰减易背景；
    - Layer 2 (深层硬负例剥离): 融合 s4/s8/s16/s32 整图全局上下文预测 w2 ∈ (0,1)，在线挖掘 H={(1-Y)&(p1>0.25)}
      重权惩罚侧立面/阴影/操场等硬负例，同时通过残差旁路完整保留剥离前原始特征，保证漏标梯度永不断流。
    """

    def __init__(self, neck_dim: int = 64, local_s2_ch: int = 32, floor_ratio: float = 0.25):
        super().__init__()
        self.floor_ratio = float(floor_ratio)
        self.s2_down = nn.Sequential(
            nn.Conv2d(local_s2_ch, 24, 3, stride=2, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
        )
        self.layer1_head = nn.Sequential(
            DSConvBlock(neck_dim + 24, 32),
            nn.Conv2d(32, 1, 1),
        )
        self.deep_fuse = nn.Sequential(
            nn.Conv2d(neck_dim * 4 + 1, neck_dim, 1, bias=False),
            _gn(neck_dim),
            nn.SiLU(inplace=True),
            DSConvBlock(neck_dim, neck_dim),
        )
        self.layer2_head = nn.Sequential(
            DSConvBlock(neck_dim, 32),
            nn.Conv2d(32, 1, 1),
        )
        self.peel_res_alpha = nn.Parameter(torch.tensor(0.35))

    def forward(
        self,
        l_rgb_s2: torch.Tensor,
        proj_feats: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        p4, p8, p16, p32 = proj_feats
        s4_hw = p4.shape[-2:]

        # Layer 1: 浅层纹理/颜色易背景软剥离
        s2_at_s4 = self.s2_down(l_rgb_s2)
        if s2_at_s4.shape[-2:] != s4_hw:
            s2_at_s4 = F.interpolate(s2_at_s4, size=s4_hw, mode='bilinear', align_corners=False)
        easy_logits_s4 = self.layer1_head(torch.cat([p4, s2_at_s4], dim=1))
        w1 = torch.sigmoid(easy_logits_s4)
        soft_w1 = self.floor_ratio + (1.0 - self.floor_ratio) * w1
        peeled_l1 = p4 * soft_w1

        # Layer 2: 整图全局上下文硬负例背景软剥离（立面/阴影/操场）
        u8 = F.interpolate(p8, size=s4_hw, mode='bilinear', align_corners=False)
        u16 = F.interpolate(p16, size=s4_hw, mode='bilinear', align_corners=False)
        u32 = F.interpolate(p32, size=s4_hw, mode='bilinear', align_corners=False)
        deep_f = self.deep_fuse(torch.cat([peeled_l1, u8, u16, u32, w1], dim=1))
        hard_logits_s4 = self.layer2_head(deep_f)
        w2 = torch.sigmoid(hard_logits_s4)
        soft_w2 = self.floor_ratio + (1.0 - self.floor_ratio) * w2

        # 残差融合：完整保留原始 p4（永不梯度断流），同时注入两层剥离后的高纯度前景表征
        fused_peeled_s4 = p4 + self.peel_res_alpha * (deep_f * soft_w2)
        return {
            'easy_logits_s4': easy_logits_s4,
            'hard_logits_s4': hard_logits_s4,
            'w1_s4': w1,
            'w2_s4': w2,
            'fused_peeled_s4': fused_peeled_s4,
        }


def two_layer_peel_loss(
    easy_logits_s4: torch.Tensor,
    hard_logits_s4: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """两层背景剥离自挖掘损失（100% 仅用二值屋顶标注，零额外背景分类标注）。"""
    ref_s4 = (F.avg_pool2d(reference.float(), 4, 4) >= 0.45).float()
    val_s4 = (F.avg_pool2d(valid.float(), 4, 4) > 0.5).float()
    if val_s4.sum() < 1.0:
        return easy_logits_s4.sum() * 0.0

    # Layer 1: 高召回偏好（宁可保留硬负例交给 Layer 2，绝不误杀真屋顶）
    e_log = easy_logits_s4.float()
    w_l1 = (1.0 + 1.0 * ref_s4) * val_s4
    l1_bce = (F.binary_cross_entropy_with_logits(e_log, ref_s4, reduction='none') * w_l1).sum() / w_l1.sum().clamp_min(1.0)
    p1 = torch.sigmoid(e_log)
    l1_inter = (p1 * ref_s4 * val_s4).flatten(1).sum(1)
    l1_union = ((p1 + ref_s4) * val_s4).flatten(1).sum(1)
    l1_dice = (1.0 - (2.0 * l1_inter + 1e-6) / (l1_union + 1e-6)).mean()

    # 在线自动挖掘硬负例：Layer 1 误报 (p1 > 0.25) 但真值为背景 (1 - ref_s4) 的侧立面/阴影/操场
    hard_neg = ((1.0 - ref_s4) * (p1.detach() > 0.25).float()) * val_s4

    # Layer 2: 对自动挖掘出的硬负例施加 4x 权重，彻底剥离立面/操场/阴影
    h_log = hard_logits_s4.float()
    w_l2 = (1.0 + 1.0 * ref_s4 + 3.0 * hard_neg) * val_s4
    l2_bce = (F.binary_cross_entropy_with_logits(h_log, ref_s4, reduction='none') * w_l2).sum() / w_l2.sum().clamp_min(1.0)
    p2 = torch.sigmoid(h_log)
    l2_inter = (p2 * ref_s4 * val_s4).flatten(1).sum(1)
    l2_union = ((p2 + ref_s4) * val_s4).flatten(1).sum(1)
    l2_dice = (1.0 - (2.0 * l2_inter + 1e-6) / (l2_union + 1e-6)).mean()

    return 0.4 * (l1_bce + 0.5 * l1_dice) + 0.6 * (l2_bce + 0.5 * l2_dice)


# =============================================================================
# 模块 2 (X1): 全图自监督找回误剥/漏标建筑 (BlankRoofRecoveryHead)
# =============================================================================

class BlankRoofRecoveryHead(nn.Module):
    """空白区漏标/误剥整栋屋顶找回器（仅输出对象级候选粗框，经 O3 范例相似度裁决，绝不做无门控逐像素软并集）。"""

    def __init__(self, neck_dim: int = 64, proto_ch: int = 3):
        super().__init__()
        in_ch = neck_dim + 1 + 1 + proto_ch  # fused_peeled_s4 + w2_s4 + blank_s4 + proto_maps_s4
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 48, 1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            DSConvBlock(48, 48),
        )
        self.center_head = nn.Conv2d(48, 1, 1)  # 漏标整栋中心热图
        self.wh_head = nn.Conv2d(48, 2, 1)      # 漏标整栋粗框宽高 (w, h)
        self.mask_head = nn.Conv2d(48, 1, 1)    # 空白区候选前景 logit
        nn.init.normal_(self.center_head.weight, std=0.02)
        nn.init.constant_(self.center_head.bias, -3.0)
        nn.init.normal_(self.mask_head.weight, std=0.02)
        nn.init.constant_(self.mask_head.bias, -2.5)
        nn.init.zeros_(self.wh_head.weight)
        nn.init.constant_(self.wh_head.bias, 1.0)

    def forward(
        self,
        fused_peeled_s4: torch.Tensor,
        w2_s4: torch.Tensor,
        current_prob: torch.Tensor,
        proto_maps_s4: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cur_s4 = F.avg_pool2d(current_prob.float(), 4, 4)
        blank_s4 = (1.0 - cur_s4).clamp(0.0, 1.0).to(fused_peeled_s4.dtype)
        feat = self.stem(torch.cat([fused_peeled_s4, w2_s4, blank_s4, proto_maps_s4.to(fused_peeled_s4.dtype)], dim=1))
        center_logits = self.center_head(feat)
        wh_px = (F.softplus(self.wh_head(feat).float()) * 32.0).clamp(16.0, 256.0)
        mask_logits = self.mask_head(feat)
        return {
            'blank_center_logits_s4': center_logits,
            'blank_wh_px_s4': wh_px,
            'blank_mask_logits_s4': mask_logits,
            'blank_s4': blank_s4.float(),
        }

    @torch.no_grad()
    def propose_blank_objects(
        self,
        blank_out: dict[str, torch.Tensor],
        w2_s4: torch.Tensor,
        proto_maps_s4: torch.Tensor,
        out_hw: tuple[int, int],
        max_objects: int = 8,
        peak_thresh: float = 0.35,
        obj_thresh: float = 0.42,
    ) -> list[list[dict]]:
        """在空白区提取局部峰值候选对象，并结合 O3 图内范例相似度做对象级纯度裁决。"""
        out_h, out_w = out_hw
        center_prob = torch.sigmoid(blank_out['blank_center_logits_s4'].float()) * blank_out['blank_s4']
        mask_prob = torch.sigmoid(blank_out['blank_mask_logits_s4'].float())
        wh_px = blank_out['blank_wh_px_s4'].float()
        w2 = w2_s4.float()
        # proto_maps_s4[:, 0:1] 是图内正屋顶范例余弦相似度 (归一化到 [0, 1])
        proto_pos = proto_maps_s4[:, 0:1].float().clamp(0.0, 1.0)

        # 3x3 局部极大值 NMS（纯 GPU）
        pooled = F.max_pool2d(center_prob, kernel_size=5, stride=1, padding=2)
        is_peak = (center_prob == pooled) & (center_prob >= peak_thresh)
        # 对象级综合纯度分：中心峰 + 深层剥离前景分 + 空白掩膜 + 图内范例相似度
        obj_score_map = 0.35 * center_prob + 0.25 * w2 + 0.25 * mask_prob + 0.15 * proto_pos

        bsz, _, s4_h, s4_w = center_prob.shape
        results: list[list[dict]] = []
        for b in range(bsz):
            ys, xs = torch.where(is_peak[b, 0])
            if ys.numel() == 0:
                results.append([])
                continue
            scores = obj_score_map[b, 0, ys, xs]
            keep = scores >= obj_thresh
            if not keep.any():
                results.append([])
                continue
            ys = ys[keep]
            xs = xs[keep]
            scores = scores[keep]
            order = torch.argsort(scores, descending=True)[:max_objects]
            objs = []
            for idx in order.tolist():
                py = int(ys[idx].item())
                px = int(xs[idx].item())
                cx = (px + 0.5) * 4.0
                cy = (py + 0.5) * 4.0
                bw = float(wh_px[b, 0, py, px].item())
                bh = float(wh_px[b, 1, py, px].item())
                x0 = max(0.0, cx - 0.5 * bw)
                y0 = max(0.0, cy - 0.5 * bh)
                x1 = min(float(out_w - 1), cx + 0.5 * bw)
                y1 = min(float(out_h - 1), cy + 0.5 * bh)
                objs.append({
                    'box_px': [x0, y0, max(x0 + 8.0, x1), max(y0 + 8.0, y1)],
                    'score': float(scores[idx].item()),
                    'cx': cx,
                    'cy': cy,
                })
            results.append(objs)
        return results

    def build_object_gated_blank_boost(
        self,
        blank_out: dict[str, torch.Tensor],
        blank_objs_batch: list[list[dict]],
        out_hw: tuple[int, int],
    ) -> torch.Tensor:
        """X1 专用：仅在通过对象级裁决的候选粗框内释放空白区新建概率，框外严格为 0（绝不污染干净背景）。"""
        mask_prob_full = F.interpolate(
            torch.sigmoid(blank_out['blank_mask_logits_s4'].float()),
            size=out_hw,
            mode='bilinear',
            align_corners=False,
        )
        bsz, _, out_h, out_w = mask_prob_full.shape
        gate_canvas = torch.zeros_like(mask_prob_full)
        for b, objs in enumerate(blank_objs_batch):
            for obj in objs:
                x0, y0, x1, y1 = obj['box_px']
                ix0, iy0 = max(0, int(x0)), max(0, int(y0))
                ix1, iy1 = min(out_w, int(math.ceil(x1))), min(out_h, int(math.ceil(y1)))
                if ix1 > ix0 and iy1 > iy0:
                    gate_canvas[b, 0, iy0:iy1, ix0:ix1] = torch.clamp(
                        gate_canvas[b, 0, iy0:iy1, ix0:ix1], min=float(obj['score'])
                    )
        return mask_prob_full * gate_canvas


def blank_recovery_loss(
    blank_out: dict[str, torch.Tensor],
    current: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
    gt_instances: torch.Tensor | None = None,
) -> torch.Tensor:
    """全图自监督漏标/误剥整栋找回损失（仅用公开二值/实例屋顶标注，聚焦空白区真漏标对象）。"""
    ref_s4 = (F.avg_pool2d(reference.float(), 4, 4) >= 0.45).float()
    cur_s4 = (F.avg_pool2d(current.float(), 4, 4) >= 0.35).float()
    val_s4 = (F.avg_pool2d(valid.float(), 4, 4) > 0.5).float()
    blank_val = (1.0 - cur_s4) * val_s4
    if blank_val.sum() < 1.0:
        return blank_out['blank_mask_logits_s4'].sum() * 0.0

    miss_mask = ref_s4 * blank_val  # 真正漏标/被抹除的屋顶区域

    # 1. 空白区候选前景 Focal-BCE + 有漏标图 Soft-Dice
    m_log = blank_out['blank_mask_logits_s4'].float()
    m_prob = torch.sigmoid(m_log)
    bce = F.binary_cross_entropy_with_logits(m_log, ref_s4, reduction='none')
    pt = torch.where(ref_s4 > 0.5, m_prob, 1.0 - m_prob).clamp(1e-5, 1.0)
    focal = ((1.0 - pt) ** 2.0) * bce
    loss_mask = (focal * blank_val).sum() / blank_val.sum().clamp_min(1.0)

    has_miss = miss_mask.flatten(1).sum(1) >= 4.0
    if has_miss.any():
        pm = (m_prob * blank_val)[has_miss]
        tm = miss_mask[has_miss]
        inter = (pm * tm).flatten(1).sum(1)
        union = (pm + tm).flatten(1).sum(1)
        loss_mask = loss_mask + 0.4 * (1.0 - (2.0 * inter + 1e-6) / (union + 1e-6)).mean()

    # 2. 漏标整栋中心热图与粗框宽高监督（从 gt_instances 自动提取缺失建筑的中心与外接框）
    c_log = blank_out['blank_center_logits_s4'].float()
    wh_pred = blank_out['blank_wh_px_s4'].float()
    bsz, _, s4_h, s4_w = c_log.shape
    c_target = torch.zeros_like(c_log)
    wh_target = torch.zeros_like(wh_pred)
    wh_weight = torch.zeros_like(c_log)

    if gt_instances is not None:
        inst_np = gt_instances.detach().cpu().numpy()
        cur_np = (current[:, 0].detach().cpu().numpy() >= 0.5)
        for b in range(bsz):
            inst_b = inst_np[b]
            cur_b = cur_np[b]
            ids = np.unique(inst_b)
            for iid in ids:
                if iid <= 0:
                    continue
                m = inst_b == iid
                area = int(m.sum())
                if area < 32:
                    continue
                # 若该栋已有覆盖率 < 20%，视为需要空白区找回的整栋漏标/误剥屋顶
                if float((m & cur_b).sum()) / float(area) >= 0.20:
                    continue
                ys, xs = np.where(m)
                y0, y1 = int(ys.min()), int(ys.max())
                x0, x1 = int(xs.min()), int(xs.max())
                cx4 = int(np.clip((0.5 * (x0 + x1)) / 4.0, 0, s4_w - 1))
                cy4 = int(np.clip((0.5 * (y0 + y1)) / 4.0, 0, s4_h - 1))
                # 在中心 3x3 邻域画高斯峰，提升召回与定位稳定性
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy4 + dy, cx4 + dx
                        if 0 <= ny < s4_h and 0 <= nx < s4_w:
                            val_g = 1.0 if (dy == 0 and dx == 0) else 0.5
                            if val_g > c_target[b, 0, ny, nx].item():
                                c_target[b, 0, ny, nx] = val_g
                wh_target[b, 0, cy4, cx4] = float(max(16, x1 - x0))
                wh_target[b, 1, cy4, cx4] = float(max(16, y1 - y0))
                wh_weight[b, 0, cy4, cx4] = 1.0

    c_prob = torch.sigmoid(c_log)
    c_bce = F.binary_cross_entropy_with_logits(c_log, c_target, reduction='none')
    c_pt = torch.where(c_target > 0.25, c_prob, 1.0 - c_prob).clamp(1e-5, 1.0)
    c_w = (1.0 + 4.0 * (c_target > 0.25).float()) * blank_val
    loss_center = (((1.0 - c_pt) ** 2.0) * c_bce * c_w).sum() / c_w.sum().clamp_min(1.0)

    if wh_weight.sum() > 0.5:
        loss_wh = (
            F.smooth_l1_loss(wh_pred / 64.0, wh_target / 64.0, beta=0.2, reduction='none') * wh_weight
        ).sum() / (wh_weight.sum() * 2.0).clamp_min(1.0)
    else:
        loss_wh = wh_pred.sum() * 0.0

    return loss_mask + 0.6 * loss_center + 0.25 * loss_wh


# =============================================================================
# 模块 3 (X2): 可微 2D FFT 相位相关 + 2.5x 外扩框邻居消歧对齐与收缩 (Box25xPhaseCorrAligner)
# =============================================================================

class DifferentiablePhaseCorr2D(nn.Module):
    """零参数可微 2D FFT 互功率谱相位相关模块（专治 5-15px 建筑屋顶整体平移 shift 短板）。

    输入两个等比例正方形 ROI 图 A (当前目标掩膜)、B (两层剥离屋顶概率) [N, 1, S, S]：
    - 乘 2D Hann 窗消除边界截断频谱泄漏；
    - 计算互功率谱归一化相位相关 R = (Fb * conj(Fa)) / (|Fb * conj(Fa)| + eps)；
    - 逆 FFT 得尖锐平移峰图 corr [N, 1, S, S]，再经温度 soft-argmax 输出亚像素平移 (dx_norm, dy_norm) 与置信度。
    """

    def __init__(self, roi_size: int = 48, temp: float = 24.0, eps: float = 1e-3):
        super().__init__()
        self.roi_size = int(roi_size)
        self.temp = float(temp)
        self.eps = float(eps)
        h1 = torch.hann_window(self.roi_size, periodic=False)
        hann2d = torch.outer(h1, h1).view(1, 1, self.roi_size, self.roi_size)
        self.register_buffer('hann2d', hann2d)
        # 中心坐标系：范围 [-1, 1]（对应最大 ±S/2 像素平移）
        coords = torch.linspace(-1.0, 1.0, self.roi_size)
        gy, gx = torch.meshgrid(coords, coords, indexing='ij')
        self.register_buffer('shift_gx', gx.view(1, 1, self.roi_size, self.roi_size))
        self.register_buffer('shift_gy', gy.view(1, 1, self.roi_size, self.roi_size))
        # 仅在物理合理半径 (<= 0.45 * S/2, 对 128px 框约 ±28px) 内搜索峰值，防远处邻居干扰
        valid_r = ((gx ** 2 + gy ** 2).sqrt() <= 0.55).float().view(1, 1, self.roi_size, self.roi_size)
        self.register_buffer('valid_r', valid_r)

    def forward(
        self,
        target_mask_roi: torch.Tensor,
        peel_prob_roi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # FFT 在 fp32 下执行以确保数值稳定与 BF16 兼容
        with torch.amp.autocast('cuda', enabled=False):
            a = target_mask_roi.float()
            b = peel_prob_roi.float()
            a_win = (a - a.mean(dim=(-2, -1), keepdim=True)) * self.hann2d
            b_win = (b - b.mean(dim=(-2, -1), keepdim=True)) * self.hann2d
            fa = torch.fft.rfft2(a_win)
            fb = torch.fft.rfft2(b_win)
            cross = fb * torch.conj(fa)
            norm = torch.sqrt(cross.real ** 2 + cross.imag ** 2 + self.eps ** 2)
            r_spec = cross / norm
            corr = torch.fft.irfft2(r_spec, s=(self.roi_size, self.roi_size))
            corr = torch.fft.fftshift(corr, dim=(-2, -1))  # [N, 1, S, S]

            # 屏蔽超出合理平移半径的区域，防止锁到旁边邻居屋顶
            masked_corr = corr * self.valid_r - (1.0 - self.valid_r) * 10.0
            prob = F.softmax(masked_corr.flatten(2) * self.temp, dim=-1).view_as(corr)
            dx_norm = (prob * self.shift_gx).sum(dim=(-2, -1))  # [N, 1] in [-1, 1] -> shift = dx_norm * (S/2)
            dy_norm = (prob * self.shift_gy).sum(dim=(-2, -1))  # [N, 1]
            # 对无先验掩膜的空白区新建框 (a.sum == 0)，自动置零偏移
            has_prior = (a.flatten(1).sum(dim=1, keepdim=True) > 1.0).float()
            dxy_norm = torch.cat([dx_norm, dy_norm], dim=1) * has_prior  # [N, 2]
            corr_vis = (corr * self.valid_r).clamp(-0.5, 1.0) * has_prior.view(-1, 1, 1, 1)
            conf = prob.flatten(2).amax(dim=-1) * has_prior  # [N, 1]
            return corr_vis, dxy_norm, conf


def _shift_roi_mask(mask_roi: torch.Tensor, dxy_norm: torch.Tensor) -> torch.Tensor:
    """用可微 grid_sample 按相位相关预测位移 dxy_norm ([-1, 1] 表示 ±S/2 格) 预平移 ROI 目标掩膜。"""
    n, _, s, _ = mask_roi.shape
    device = mask_roi.device
    steps = torch.linspace(-1.0, 1.0, s, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(steps, steps, indexing='ij')
    # 注意 dxy_norm=1 表示移动 S/2 格，即归一化坐标移动 1.0
    gx_s = gx.unsqueeze(0) - dxy_norm[:, 0].view(n, 1, 1)
    gy_s = gy.unsqueeze(0) - dxy_norm[:, 1].view(n, 1, 1)
    grid = torch.stack([gx_s, gy_s], dim=-1)
    return F.grid_sample(mask_roi.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)


class Box25xPhaseCorrAligner(nn.Module):
    """2.5x 外扩框统一纠错与收缩模块（严格守住两条铁律）。

    铁律 1（不丢整图全局特征）: 融合整图 Lite-VMamba s4(64) + s8(64) ROIAlign + 原图 s2(32) + RGB(3)；
    铁律 2（消除框内邻居歧义）: 显式注入 3 通道条件 [target_mask, center_gauss, other_neighbors_mask]
           + 可微 2D FFT 相位相关图与预平移目标掩膜 -> 仅输出当前目标单栋的粗屋顶并收缩为 1.25x 紧致框。
    """

    def __init__(
        self,
        neck_dim: int = 64,
        local_s2_ch: int = 32,
        roi_size: int = 48,
        min_box_side: float = 128.0,
        expand_scale: float = 2.5,
    ):
        super().__init__()
        self.roi_size = int(roi_size)
        self.min_box_side = float(min_box_side)
        self.expand_scale = float(expand_scale)
        self.phase_corr = DifferentiablePhaseCorr2D(roi_size=roi_size)

        # 压缩整图 s4/s8 与局部 s2，控制计算量
        self.s4_compress = nn.Sequential(nn.Conv2d(neck_dim, 32, 1, bias=False), _gn(32), nn.SiLU(inplace=True))
        self.s8_compress = nn.Sequential(nn.Conv2d(neck_dim, 16, 1, bias=False), _gn(16), nn.SiLU(inplace=True))
        self.s2_compress = nn.Sequential(nn.Conv2d(local_s2_ch, 16, 1, bias=False), _gn(16), nn.SiLU(inplace=True))

        # 48 (s4+s8) + 16 (s2) + 3 (rgb) + 3 (target/center/neighbors) + 3 (peel/corr/shifted_target) = 73ch
        in_ch = 32 + 16 + 16 + 3 + 3 + 3
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, 48, 3, padding=1, bias=False), _gn(48), nn.SiLU(inplace=True), DSConvBlock(48, 48))
        self.down = DSConvBlock(48, 64, stride=2)
        self.mid = DSConvBlock(64, 64)
        self.up_fuse = nn.Sequential(nn.Conv2d(64 + 48, 48, 1, bias=False), _gn(48), nn.SiLU(inplace=True), DSConvBlock(48, 32))
        self.mask_head = nn.Conv2d(32, 1, 1)
        self.meta_head = nn.Sequential(nn.Linear(64 + 3, 32), nn.SiLU(inplace=True), nn.Linear(32, 3))  # [dx_res, dy_res, gate_logit]
        nn.init.normal_(self.meta_head[-1].weight, std=0.01)
        with torch.no_grad():
            self.meta_head[-1].bias.copy_(torch.tensor([0.0, 0.0, -1.0]))

        # 预计算 ROI 中心高斯核 [1, 1, S, S]
        steps = torch.linspace(-1.0, 1.0, roi_size)
        gy, gx = torch.meshgrid(steps, steps, indexing='ij')
        gauss = torch.exp(-(gx ** 2 + gy ** 2) / (2.0 * 0.22 ** 2)).view(1, 1, roi_size, roi_size)
        self.register_buffer('center_gauss', gauss)

    def forward_rois(
        self,
        s4_c: torch.Tensor,
        s8_c: torch.Tensor,
        s2_c: torch.Tensor,
        norm_rgb_b: torch.Tensor,
        peel_prob_b: torch.Tensor,
        cur_prob_b: torch.Tensor,
        target_masks_b: torch.Tensor,   # [N, 1, H_cur, W_cur] 或直接已采样好的 [N, 1, S, S]
        boxes_px: torch.Tensor,         # [N, 4] (x0, y0, x1, y1)
        out_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        out_h, out_w = out_hw
        n = boxes_px.shape[0]
        boxes_norm = _boxes_px_to_norm(boxes_px, out_h, out_w)
        s = self.roi_size

        r_s4 = _roi_align_pure_torch(s4_c, boxes_norm, out_size=s)
        r_s8 = _roi_align_pure_torch(s8_c, boxes_norm, out_size=s)
        r_s2 = _roi_align_pure_torch(s2_c, boxes_norm, out_size=s)
        r_rgb = _roi_align_pure_torch(norm_rgb_b, boxes_norm, out_size=s)
        r_peel = _roi_align_pure_torch(peel_prob_b, boxes_norm, out_size=s)
        r_cur = _roi_align_pure_torch(cur_prob_b, boxes_norm, out_size=s)

        r_target = target_masks_b.float()  # [N, 1, S, S]
        r_neighbors = (r_cur - r_target).clamp(0.0, 1.0)
        r_center = self.center_gauss.expand(n, -1, -1, -1)

        # 可微 2D FFT 相位相关：在 2.5x 框内自动锁位刚性平移
        corr_map, dxy_pc, pc_conf = self.phase_corr(r_target, r_peel)
        r_shifted = _shift_roi_mask(r_target, dxy_pc)

        x = torch.cat([r_s4, r_s8, r_s2, r_rgb, r_target, r_center, r_neighbors, r_peel, corr_map, r_shifted], dim=1)
        x = x.to(s4_c.dtype)
        e1 = self.enc1(x)
        m = self.mid(self.down(e1))
        up = F.interpolate(m, size=(s, s), mode='bilinear', align_corners=False)
        dec = self.up_fuse(torch.cat([up, e1], dim=1))
        coarse_logit = self.mask_head(dec).float()  # [N, 1, S, S]
        coarse_prob = torch.sigmoid(coarse_logit)

        pooled = F.adaptive_avg_pool2d(m.float(), 1).flatten(1)
        meta = self.meta_head(torch.cat([pooled, dxy_pc, pc_conf], dim=1).to(s4_c.dtype)).float()
        dxy_total_norm = (dxy_pc + 0.35 * torch.tanh(meta[:, :2])).clamp(-0.7, 0.7)
        inst_gate = torch.sigmoid(meta[:, 2:3])  # [N, 1]

        # 由粗到细：根据 coarse_prob 自动收缩出 1.25x 紧致框 B_tight（供 X3 原分辨率 SDF 精画轮廓）
        tight_boxes_px = self._contract_to_tight_boxes(boxes_px, coarse_prob, dxy_total_norm, out_hw)
        return {
            'coarse_logit': coarse_logit,
            'coarse_prob': coarse_prob,
            'dxy_pc_norm': dxy_pc,
            'dxy_total_norm': dxy_total_norm,
            'inst_gate': inst_gate,
            'tight_boxes_px': tight_boxes_px,
            'r_target': r_target,
            'r_neighbors': r_neighbors,
        }

    @torch.no_grad()
    def _contract_to_tight_boxes(
        self,
        boxes_px: torch.Tensor,
        coarse_prob: torch.Tensor,
        dxy_norm: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> torch.Tensor:
        out_h, out_w = out_hw
        n, _, s, _ = coarse_prob.shape
        out_boxes = []
        prob_np = coarse_prob[:, 0].detach().cpu().numpy()
        boxes_np = boxes_px.detach().cpu().numpy()
        dxy_np = dxy_norm.detach().cpu().numpy()
        for i in range(n):
            bx0, by0, bx1, by1 = boxes_np[i]
            bw = max(bx1 - bx0, 4.0)
            bh = max(by1 - by0, 4.0)
            ys, xs = np.where(prob_np[i] >= 0.35)
            if len(ys) >= 4:
                tx0 = bx0 + (float(xs.min()) / max(s - 1, 1)) * bw
                tx1 = bx0 + (float(xs.max()) / max(s - 1, 1)) * bw
                ty0 = by0 + (float(ys.min()) / max(s - 1, 1)) * bh
                ty1 = by0 + (float(ys.max()) / max(s - 1, 1)) * bh
                out_boxes.append(_expand_square_box(tx0, ty0, tx1, ty1, scale=1.30, min_side=48.0, h=out_h, w=out_w))
            else:
                # 若粗预测太弱，以相位相关平移后的中心取 1.25x 紧致框
                cx = 0.5 * (bx0 + bx1) + float(dxy_np[i, 0]) * 0.5 * bw
                cy = 0.5 * (by0 + by1) + float(dxy_np[i, 1]) * 0.5 * bh
                side = max(0.55 * max(bw, bh), 48.0)
                out_boxes.append(_expand_square_box(cx - 0.35 * side, cy - 0.35 * side, cx + 0.35 * side, cy + 0.35 * side, scale=1.25, min_side=48.0, h=out_h, w=out_w))
        return torch.tensor(out_boxes, device=boxes_px.device, dtype=torch.float32)


# =============================================================================
# 模块 4 (X3): 1.25x 紧致框原分辨率截断 SDF 轮廓校准头 (TightBoxTruncatedSDFHead)
# =============================================================================

class TightBoxTruncatedSDFHead(nn.Module):
    """原分辨率 1.25x 紧致框截断有符号距离场（Truncated SDF）轮廓校准头。

    在 64x64 紧致高分网格上融合：原生 1px RGB 裁片 + s2 细节 + 整图 s4 全局语义 + X2 粗对齐掩膜 + 邻居排除掩膜，
    输出归一化截断 SDF phi ∈ [-1, 1]（±16px 窄带监督，零等值线定最终锐利边界）及对象级采纳分 obj_accept。
    """

    def __init__(self, roi_size: int = 64, trunc_px: float = 16.0, sharp_beta: float = 10.0):
        super().__init__()
        self.roi_size = int(roi_size)
        self.trunc_px = float(trunc_px)
        self.sharp_beta = float(sharp_beta)

        # 32 (s4_c) + 16 (s2_c) + 3 (raw_rgb) + 4 (coarse_prob, orig_target, neighbors, peel_prob) = 55ch
        in_ch = 32 + 16 + 3 + 4
        self.e1 = nn.Sequential(nn.Conv2d(in_ch, 48, 3, padding=1, bias=False), _gn(48), nn.SiLU(inplace=True), DSConvBlock(48, 48))
        self.e2 = DSConvBlock(48, 64, stride=2)
        self.e3 = DSConvBlock(64, 64, stride=2)
        self.u2 = nn.Sequential(nn.Conv2d(64 + 64, 48, 1, bias=False), _gn(48), nn.SiLU(inplace=True), DSConvBlock(48, 48))
        self.u1 = nn.Sequential(nn.Conv2d(48 + 48, 32, 1, bias=False), _gn(32), nn.SiLU(inplace=True), DSConvBlock(32, 32))
        self.sdf_out = nn.Conv2d(32, 1, 1)  # tanh -> [-1, 1]
        self.obj_accept_head = nn.Sequential(
            nn.Linear(64 + 32, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )
        nn.init.normal_(self.obj_accept_head[-1].weight, std=0.02)
        nn.init.constant_(self.obj_accept_head[-1].bias, 0.5)

    def forward_rois(
        self,
        s4_c: torch.Tensor,
        s2_c: torch.Tensor,
        norm_rgb_b: torch.Tensor,
        peel_prob_b: torch.Tensor,
        cur_prob_b: torch.Tensor,
        coarse_prob_25x: torch.Tensor,
        boxes_25x_px: torch.Tensor,
        tight_boxes_px: torch.Tensor,
        orig_target_25x: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        out_h, out_w = out_hw
        s = self.roi_size
        tight_norm = _boxes_px_to_norm(tight_boxes_px, out_h, out_w)

        r_s4 = _roi_align_pure_torch(s4_c, tight_norm, out_size=s)
        r_s2 = _roi_align_pure_torch(s2_c, tight_norm, out_size=s)
        r_rgb = _roi_align_pure_torch(norm_rgb_b, tight_norm, out_size=s)
        r_peel = _roi_align_pure_torch(peel_prob_b, tight_norm, out_size=s)
        r_cur = _roi_align_pure_torch(cur_prob_b, tight_norm, out_size=s)

        # 将 2.5x 框内的 coarse_prob 与 orig_target 精确重投影到 1.25x 紧致框坐标系
        r_coarse, r_orig_target = self._reproject_25x_to_tight(
            coarse_prob_25x, orig_target_25x, boxes_25x_px, tight_boxes_px, s
        )
        r_neighbors = (r_cur - r_orig_target).clamp(0.0, 1.0)

        x = torch.cat([r_s4, r_s2, r_rgb, r_coarse, r_orig_target, r_neighbors, r_peel], dim=1).to(s4_c.dtype)
        f1 = self.e1(x)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        d2 = self.u2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False), f2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, size=(s, s), mode='bilinear', align_corners=False), f1], dim=1))

        phi = torch.tanh(self.sdf_out(d1).float())  # [-1, 1]
        sdf_prob = torch.sigmoid(self.sharp_beta * phi)

        # 对象级采纳分（保护未出错的干净建筑不被扰动）
        emb = torch.cat([F.adaptive_avg_pool2d(f3.float(), 1).flatten(1), F.adaptive_avg_pool2d(d1.float(), 1).flatten(1)], dim=1)
        obj_accept_logit = self.obj_accept_head(emb.to(s4_c.dtype)).float()
        obj_accept_prob = torch.sigmoid(obj_accept_logit)
        return {
            'phi': phi,
            'sdf_prob': sdf_prob,
            'obj_accept_logit': obj_accept_logit,
            'obj_accept_prob': obj_accept_prob,
            'r_orig_target': r_orig_target,
            'r_neighbors': r_neighbors,
        }

    @staticmethod
    def _reproject_25x_to_tight(
        coarse_25x: torch.Tensor,
        orig_25x: torch.Tensor,
        boxes_25x: torch.Tensor,
        tight_boxes: torch.Tensor,
        out_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = boxes_25x.shape[0]
        device = boxes_25x.device
        steps = torch.linspace(0.0, 1.0, out_size, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(steps, steps, indexing='ij')  # [S, S]
        # 紧致框在全图像素坐标中的采样点
        tx0 = tight_boxes[:, 0:1].unsqueeze(-1)
        ty0 = tight_boxes[:, 1:2].unsqueeze(-1)
        tx1 = tight_boxes[:, 2:3].unsqueeze(-1)
        ty1 = tight_boxes[:, 3:4].unsqueeze(-1)
        px = tx0 + (tx1 - tx0) * gx.unsqueeze(0)
        py = ty0 + (ty1 - ty0) * gy.unsqueeze(0)
        # 映射回 2.5x 框 [-1, 1] 归一化坐标
        bx0 = boxes_25x[:, 0:1].unsqueeze(-1)
        by0 = boxes_25x[:, 1:2].unsqueeze(-1)
        bw = (boxes_25x[:, 2:3] - boxes_25x[:, 0:1]).clamp_min(1.0).unsqueeze(-1)
        bh = (boxes_25x[:, 3:4] - boxes_25x[:, 1:2]).clamp_min(1.0).unsqueeze(-1)
        ux = ((px - bx0) / bw) * 2.0 - 1.0
        uy = ((py - by0) / bh) * 2.0 - 1.0
        grid = torch.stack([ux, uy], dim=-1)  # [N, S, S, 2]
        c_rep = F.grid_sample(coarse_25x.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        o_rep = F.grid_sample(orig_25x.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        return c_rep, o_rep


def narrow_band_sdf_loss(
    phi: torch.Tensor,
    sdf_prob: torch.Tensor,
    gt_mask_roi: torch.Tensor,
    boxes_px: torch.Tensor,
    orig_target_roi: torch.Tensor,
    obj_accept_logit: torch.Tensor | None = None,
    trunc_px: float = 16.0,
) -> torch.Tensor:
    """原分辨率轮廓 ±16px 窄带截断 SDF + 零等值线软 IoU + Eikonal 正则 + 对象级接受监督。"""
    n, _, s, _ = phi.shape
    if n == 0:
        return phi.sum() * 0.0
    gt_np = gt_mask_roi[:, 0].detach().cpu().numpy()
    boxes_np = boxes_px.detach().cpu().numpy()
    phi_gt_list = []
    px_per_grid_list = []
    for i in range(n):
        side_px = max(float(boxes_np[i, 2] - boxes_np[i, 0]), 4.0)
        ppg = side_px / float(max(s - 1, 1))
        px_per_grid_list.append(ppg)
        phi_gt_list.append(compute_truncated_sdf_np(gt_np[i], trunc_px=trunc_px, px_per_grid=ppg))
    phi_gt = torch.from_numpy(np.stack(phi_gt_list, axis=0)).unsqueeze(1).to(device=phi.device, dtype=torch.float32)
    ppg_t = torch.tensor(px_per_grid_list, device=phi.device, dtype=torch.float32).view(n, 1, 1, 1)

    # 1. 轮廓 ±16px 窄带 Smooth-L1（避免大片远背景稀释回归梯度）
    band = (phi_gt.abs() < 0.98).float()
    if band.sum() < 1.0:
        band = torch.ones_like(phi_gt)
    l_sdf = (F.smooth_l1_loss(phi.float(), phi_gt, beta=0.1, reduction='none') * band).sum() / band.sum().clamp_min(1.0)

    # 2. 零等值线软 IoU + Soft-Dice（直接将零等值线钉死在真实屋顶锐利边缘）
    gt_f = (gt_mask_roi.float() >= 0.5).float()
    p_f = sdf_prob.float()
    inter = (p_f * gt_f).flatten(1).sum(1)
    union_iou = (p_f + gt_f - p_f * gt_f).flatten(1).sum(1)
    l_iou = (1.0 - (inter + 1e-5) / (union_iou + 1e-5)).mean()

    # 3. 窄带 Eikonal 梯度正则：|∇phi| 应等于 ppg / trunc_px
    gx = phi.float()[:, :, :, 1:] - phi.float()[:, :, :, :-1]
    gy = phi.float()[:, :, 1:, :] - phi.float()[:, :, :-1, :]
    gx_p = F.pad(gx, (0, 1, 0, 0))
    gy_p = F.pad(gy, (0, 0, 0, 1))
    grad_norm = torch.sqrt(gx_p ** 2 + gy_p ** 2 + 1e-6)
    target_gn = (ppg_t / float(trunc_px)).clamp(0.02, 0.5)
    eik_band = (phi_gt.abs() < 0.85).float()
    if eik_band.sum() > 1.0:
        l_eik = (((grad_norm - target_gn) / target_gn) ** 2 * eik_band).sum() / eik_band.sum().clamp_min(1.0)
    else:
        l_eik = phi.sum() * 0.0

    loss = 1.2 * l_sdf + 1.0 * l_iou + 0.08 * l_eik

    # 4. 对象级质量/采纳裁决监督（提升实例 IoU 才采纳，干净实例压低采纳分）
    if obj_accept_logit is not None:
        with torch.no_grad():
            o_bin = (orig_target_roi.float() >= 0.5).float()
            p_bin = (p_f.detach() >= 0.5).float()
            i_bef = (o_bin * gt_f).flatten(1).sum(1)
            u_bef = (o_bin + gt_f - o_bin * gt_f).flatten(1).sum(1)
            iou_bef = (i_bef + 1e-5) / (u_bef + 1e-5)
            i_aft = (p_bin * gt_f).flatten(1).sum(1)
            u_aft = (p_bin + gt_f - p_bin * gt_f).flatten(1).sum(1)
            iou_aft = (i_aft + 1e-5) / (u_aft + 1e-5)
            acc_t = (iou_aft > iou_bef + 0.015).float().unsqueeze(1)
        loss = loss + 0.25 * F.binary_cross_entropy_with_logits(obj_accept_logit.float(), acc_t)
    return loss


# =============================================================================
# 统一主类: RoofPeelBoxSDFCorrector (支持 X1 / X2 / X3 / X4 单模块逐级消融)
# =============================================================================

class RoofPeelBoxSDFCorrector(GLLightMambaCorrector):
    """RoofPeel-BoxSDF 跨范式轻量化屋顶标注纠错网络（继承 Lite-VMamba-T + LocalBranch + O3 + DySample + O4 底座）。

    单模块递增档位：
    - X1: use_peeler=True, use_blank_recovery=True
    - X2: X1 + use_box25_phasecorr=True
    - X3: X2 + use_tight_sdf=True
    - X4: X3 + use_phys3d_aux=True（训练期 BONAI 3D 偏移+立面负类+精度线蒸馏，推理 0 新增开销）
    """

    def __init__(
        self,
        use_peeler: bool = True,
        use_blank_recovery: bool = True,
        use_box25_phasecorr: bool = False,
        use_tight_sdf: bool = False,
        use_phys3d_aux: bool = False,
        max_train_rois: int = 16,
        max_eval_rois: int = 40,
        max_blank_objs: int = 8,
        **kwargs,
    ):
        kwargs.setdefault('backbone_mode', 'lite')
        kwargs.setdefault('use_local_branch', True)
        kwargs.setdefault('use_o1_birth', False)
        kwargs.setdefault('use_o2_center_fg', False)
        kwargs.setdefault('use_o3_prototype', True)
        kwargs.setdefault('use_shift_warp', False)
        kwargs.setdefault('use_dysample_s1', True)
        kwargs.setdefault('use_o4_geo_accept', True)
        super().__init__(**kwargs)

        self.use_peeler = bool(use_peeler)
        self.use_blank_recovery = bool(use_blank_recovery)
        self.use_box25_phasecorr = bool(use_box25_phasecorr)
        self.use_tight_sdf = bool(use_tight_sdf) and self.use_box25_phasecorr
        self.use_phys3d_aux = bool(use_phys3d_aux)
        self.max_train_rois = int(max_train_rois)
        self.max_eval_rois = int(max_eval_rois)
        self.max_blank_objs = int(max_blank_objs)

        # X1: 两层软背景剥离 + 全图漏标对象级找回
        self.peeler = TwoLayerSoftBackgroundPeeler(neck_dim=self.neck_dim, local_s2_ch=32) if self.use_peeler else None
        self.blank_recovery = BlankRoofRecoveryHead(neck_dim=self.neck_dim, proto_ch=3) if self.use_blank_recovery else None

        # X2: 2.5x 外扩框 + 2D FFT 相位相关 + 邻居消歧对齐与收缩
        self.box25_aligner = Box25xPhaseCorrAligner(neck_dim=self.neck_dim, local_s2_ch=32) if self.use_box25_phasecorr else None

        # X3: 1.25x 紧致框原分辨率截断 SDF 轮廓校准
        self.tight_sdf_head = TightBoxTruncatedSDFHead(roi_size=64, trunc_px=16.0, sharp_beta=10.0) if self.use_tight_sdf else None

        # X4: 训练期专用 3D 屋顶-地基偏移 + 纯立面负类辅助头（推理期跳过，零额外推理耗时）
        if self.use_phys3d_aux:
            self.phys_offset_head = nn.Sequential(DSConvBlock(self.neck_dim, 32), nn.Conv2d(32, 2, 1))
            self.phys_facade_head = nn.Sequential(DSConvBlock(self.neck_dim, 32), nn.Conv2d(32, 1, 1))
        else:
            self.phys_offset_head = None
            self.phys_facade_head = None

        # 扩展底座 proposal_head 与 accept_head 的附加通道：
        # peeler: +2 (w1_full, w2_full); blank_recovery: +1 (obj_blank_boost); box25/sdf: +3 (inst_add, inst_erase, inst_cov)
        extra_new = (2 if self.use_peeler else 0) + (1 if self.use_blank_recovery else 0) + (3 if self.use_box25_phasecorr else 0)
        if extra_new > 0:
            old_prop_in = self.proposal_head[0].in_channels
            self.proposal_head[0] = nn.Conv2d(old_prop_in + extra_new, 16, 1, bias=False)
            old_acc_in = self.accept_head.classifier[0].in_channels
            self.accept_head.classifier[0] = nn.Conv2d(old_acc_in + extra_new, 24, 1, bias=False)

        # 轻量实例-整图残差融合门控（仅当启用 box25/sdf 时，将单实例精画轮廓无冲突并入全图候选）
        if self.use_box25_phasecorr:
            self.inst_canvas_fuse = nn.Sequential(
                nn.Conv2d(6, 16, 3, padding=1, bias=False),
                _gn(16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 2, 1),  # [inst_delta_logit, inst_blend_gate]
            )
            nn.init.normal_(self.inst_canvas_fuse[-1].weight, std=0.02)
            with torch.no_grad():
                self.inst_canvas_fuse[-1].bias.copy_(torch.tensor([0.0, -1.0]))
        else:
            self.inst_canvas_fuse = None

    def encode_rgb(self, rgb: torch.Tensor) -> dict:
        cache = super().encode_rgb(rgb)
        out_hw = cache['out_hw']
        proj_feats = list(cache['proj_feats'])

        if self.peeler is not None:
            peel_out = self.peeler(cache['l_rgb_s2'], proj_feats)
            proj_feats[0] = peel_out['fused_peeled_s4']
            cache['proj_feats'] = proj_feats
            cache['peel_out'] = peel_out
            cache['w1_full'] = F.interpolate(peel_out['w1_s4'].float(), size=out_hw, mode='bilinear', align_corners=False)
            cache['w2_full'] = F.interpolate(peel_out['w2_s4'].float(), size=out_hw, mode='bilinear', align_corners=False)
            # 更新 O3 原型嵌入基于剥离后更纯净的 s4 特征
            if self.o3_matcher is not None:
                cache['proto_emb_s4'] = self.o3_matcher.encode_embed(proj_feats[0])
        else:
            cache['peel_out'] = None

        if self.box25_aligner is not None:
            # 预压缩静态 ROI 特征（多轮闭环仅算一次！）
            cache['roi_s4_c'] = self.box25_aligner.s4_compress(proj_feats[0])
            cache['roi_s8_c'] = self.box25_aligner.s8_compress(proj_feats[1])
            cache['roi_s2_c'] = self.box25_aligner.s2_compress(cache['l_rgb_s2'])

        if self.phys_offset_head is not None and self.training:
            cache['phys_offset_s4'] = self.phys_offset_head(proj_feats[0])
            cache['phys_facade_s4'] = self.phys_facade_head(proj_feats[0])
        return cache

    def _run_box_sdf_pipeline(
        self,
        cache: dict,
        current_probability: torch.Tensor,
        peel_prob_full: torch.Tensor,
        blank_objs_batch: list[list[dict]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        """执行 2.5x 框相位相关对齐 -> (可选) 1.25x 紧致框截断 SDF，并无冲突拼回全图画布。"""
        bsz, _, out_h, out_w = current_probability.shape
        device = current_probability.device
        add_per_b: list[torch.Tensor] = []
        erase_per_b: list[torch.Tensor] = []
        cov_per_b: list[torch.Tensor] = []
        roi_records: list[dict] = []

        max_rois = self.max_train_rois if self.training else self.max_eval_rois
        cur_s4_np = (F.avg_pool2d(current_probability.detach().float(), 4, 4)[:, 0].cpu().numpy() >= 0.35)
        s_coarse = self.box25_aligner.roi_size

        for b in range(bsz):
            add_b = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)
            erase_b = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)
            cov_b = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)

            labels_s4, inst_list = _extract_instances_s4(cur_s4_np[b], max_instances=max_rois)
            blank_objs = blank_objs_batch[b][: self.max_blank_objs] if b < len(blank_objs_batch) else []
            if not inst_list and not blank_objs:
                add_per_b.append(add_b)
                erase_per_b.append(erase_b)
                cov_per_b.append(cov_b)
                continue

            boxes_25x_list: list[list[float]] = []
            orig_boxes_list: list[list[float]] = []
            target_rois_list: list[torch.Tensor] = []
            is_blank_flags: list[bool] = []
            inst_iids: list[int] = []

            labels_s4_t = torch.from_numpy(labels_s4).to(device=device)

            # 1. 已有实例：2.5x 外扩正方形框（min_side >= 128px）
            for iid, sx0, sy0, sx1, sy1 in inst_list:
                px0, py0, px1, py1 = sx0 * 4.0, sy0 * 4.0, sx1 * 4.0, sy1 * 4.0
                b25 = _expand_square_box(px0, py0, px1, py1, self.box25_aligner.expand_scale, self.box25_aligner.min_box_side, out_h, out_w)
                boxes_25x_list.append(b25)
                orig_boxes_list.append([px0, py0, px1, py1])
                is_blank_flags.append(False)
                inst_iids.append(iid)

                # 在 s4 构造纯单栋目标掩膜并按同一 2.5x 框采样到 s_coarse x s_coarse
                t_s4 = (labels_s4_t == iid).float().view(1, 1, labels_s4.shape[0], labels_s4.shape[1])
                b_norm = _boxes_px_to_norm(torch.tensor([b25], device=device, dtype=torch.float32), out_h, out_w)
                target_rois_list.append(_roi_align_pure_torch(t_s4, b_norm, out_size=s_coarse))

            # 2. 空白区对象级找回候选粗框：同样 2.5x 外扩进入统一精画管道
            for obj in blank_objs:
                px0, py0, px1, py1 = obj['box_px']
                b25 = _expand_square_box(px0, py0, px1, py1, 2.2, self.box25_aligner.min_box_side, out_h, out_w)
                boxes_25x_list.append(b25)
                orig_boxes_list.append([px0, py0, px1, py1])
                is_blank_flags.append(True)
                inst_iids.append(-1)
                target_rois_list.append(torch.zeros((1, 1, s_coarse, s_coarse), device=device, dtype=torch.float32))

            boxes_25x_t = torch.tensor(boxes_25x_list, device=device, dtype=torch.float32)  # [N, 4]
            target_rois_t = torch.cat(target_rois_list, dim=0)  # [N, 1, S, S]

            b25_out = self.box25_aligner.forward_rois(
                s4_c=cache['roi_s4_c'][b : b + 1],
                s8_c=cache['roi_s8_c'][b : b + 1],
                s2_c=cache['roi_s2_c'][b : b + 1],
                norm_rgb_b=cache['norm_rgb'][b : b + 1],
                peel_prob_b=peel_prob_full[b : b + 1],
                cur_prob_b=current_probability[b : b + 1],
                target_masks_b=target_rois_t,
                boxes_px=boxes_25x_t,
                out_hw=(out_h, out_w),
            )

            sdf_out = None
            if self.tight_sdf_head is not None:
                sdf_out = self.tight_sdf_head.forward_rois(
                    s4_c=cache['roi_s4_c'][b : b + 1],
                    s2_c=cache['roi_s2_c'][b : b + 1],
                    norm_rgb_b=cache['norm_rgb'][b : b + 1],
                    peel_prob_b=peel_prob_full[b : b + 1],
                    cur_prob_b=current_probability[b : b + 1],
                    coarse_prob_25x=b25_out['coarse_prob'],
                    boxes_25x_px=boxes_25x_t,
                    tight_boxes_px=b25_out['tight_boxes_px'],
                    orig_target_25x=b25_out['r_target'],
                    out_hw=(out_h, out_w),
                )
                paste_boxes = b25_out['tight_boxes_px']
                paste_probs = sdf_out['sdf_prob']
                paste_gates = sdf_out['obj_accept_prob']
                paste_orig_target = sdf_out['r_orig_target']
                paste_neighbors = sdf_out['r_neighbors']
            else:
                paste_boxes = boxes_25x_t
                paste_probs = b25_out['coarse_prob']
                paste_gates = b25_out['inst_gate']
                paste_orig_target = b25_out['r_target']
                paste_neighbors = b25_out['r_neighbors']

            # 无冲突单实例拼回全图画布：
            # 1) 新增通道取 max_i(gate_i * p_i)：相邻屋顶永不相互抵消！
            # 2) 清除通道仅在自身旧掩膜外扩区且排除邻居区内生效：精准清除平移残影/误标立面，绝不误删邻居！
            # 同时额外用 2.5x 框的 coarse_prob 清除超出 1.25x 紧致框的旧平移残影
            boxes_np = paste_boxes.detach().cpu().numpy()
            for i in range(boxes_25x_t.shape[0]):
                g_i = paste_gates[i : i + 1].view(1, 1, 1, 1)
                x0, y0, x1, y1 = boxes_np[i]
                ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
                ix1, iy1 = min(out_w, int(round(x1))), min(out_h, int(round(y1)))
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                bh_i, bw_i = iy1 - iy0, ix1 - ix0
                p_up = F.interpolate(paste_probs[i : i + 1], size=(bh_i, bw_i), mode='bilinear', align_corners=False)
                t_up = F.interpolate(paste_orig_target[i : i + 1], size=(bh_i, bw_i), mode='bilinear', align_corners=False)
                nb_up = F.interpolate(paste_neighbors[i : i + 1], size=(bh_i, bw_i), mode='bilinear', align_corners=False)

                add_i = (g_i * p_up)[0, 0]
                own_zone = (t_up > 0.2).float() * (1.0 - (nb_up > 0.35).float())
                erase_i = (g_i * (1.0 - p_up) * own_zone)[0, 0]
                cov_i = g_i[0, 0, 0, 0].expand(bh_i, bw_i)

                pad_cfg = (ix0, out_w - ix1, iy0, out_h - iy1)
                add_b = torch.maximum(add_b, F.pad(add_i, pad_cfg))
                erase_b = torch.maximum(erase_b, F.pad(erase_i, pad_cfg))
                cov_b = torch.maximum(cov_b, F.pad(cov_i, pad_cfg))

                # 若使用了 1.25x 紧致框且发生了平移，需用 2.5x 粗框同步清理落在紧致框外的旧平移残影
                if self.tight_sdf_head is not None and not is_blank_flags[i]:
                    bx0, by0, bx1, by1 = boxes_25x_list[i]
                    j0, k0 = max(0, int(round(bx0))), max(0, int(round(by0)))
                    j1, k1 = min(out_w, int(round(bx1))), min(out_h, int(round(by1)))
                    if j1 > j0 and k1 > k0:
                        c25_up = F.interpolate(b25_out['coarse_prob'][i : i + 1], size=(k1 - k0, j1 - j0), mode='bilinear', align_corners=False)
                        t25_up = F.interpolate(b25_out['r_target'][i : i + 1], size=(k1 - k0, j1 - j0), mode='bilinear', align_corners=False)
                        nb25_up = F.interpolate(b25_out['r_neighbors'][i : i + 1], size=(k1 - k0, j1 - j0), mode='bilinear', align_corners=False)
                        ghost_erase = (g_i * (1.0 - c25_up) * (t25_up > 0.25).float() * (1.0 - (nb25_up > 0.35).float()))[0, 0]
                        erase_b = torch.maximum(erase_b, F.pad(ghost_erase, (j0, out_w - j1, k0, out_h - k1)))

            add_per_b.append(add_b)
            erase_per_b.append(erase_b)
            cov_per_b.append(cov_b)

            if self.training:
                roi_records.append({
                    'batch_idx': b,
                    'boxes_25x_px': boxes_25x_t,
                    'orig_boxes_px': orig_boxes_list,
                    'tight_boxes_px': b25_out['tight_boxes_px'],
                    'coarse_logit': b25_out['coarse_logit'],
                    'coarse_prob': b25_out['coarse_prob'],
                    'dxy_total_norm': b25_out['dxy_total_norm'],
                    'inst_gate': b25_out['inst_gate'],
                    'r_target_25x': b25_out['r_target'],
                    'is_blank': is_blank_flags,
                    'sdf_out': sdf_out,
                })

        inst_add = torch.stack(add_per_b, dim=0).unsqueeze(1)
        inst_erase = torch.stack(erase_per_b, dim=0).unsqueeze(1)
        inst_cov = torch.stack(cov_per_b, dim=0).unsqueeze(1)
        return inst_add, inst_erase, inst_cov, roi_records

    def step_with_cached_rgb(
        self,
        cache: dict,
        current_probability: torch.Tensor,
        last_change: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out_hw = cache['out_hw']
        proj_feats = list(cache['proj_feats'])
        enh_cached = cache['enh_cached']
        rgb_roof_logits = cache['rgb_roof_logits']
        rgb_prob = torch.sigmoid(rgb_roof_logits.detach())

        prior_in = torch.cat([current_probability, last_change], dim=1)
        prior_s2, prior_s4_to_s32 = self.prior_encoder(prior_in)
        local_s2, enhanced_s4, _ = self.local_branch.forward_step(
            l_rgb_s2=cache['l_rgb_s2'],
            l_rgb_s4=cache['l_rgb_s4'],
            prior_s2=prior_s2,
            prior_s4=prior_s4_to_s32[0],
            global_s4=proj_feats[0],
            rgb_prob=rgb_prob,
            current_prob=current_probability,
        )
        proj_feats[0] = enhanced_s4

        dec_s4, dec_full = self.neck_decoder.decode(
            proj_feats=proj_feats,
            enh_cached=enh_cached,
            prior_feats_s4_to_s32=prior_s4_to_s32,
            out_hw=out_hw,
            local_s2=local_s2,
            raw_rgb_full=cache.get('norm_rgb'),
            current_full=current_probability,
        )

        # O3 图内范例原型相似度
        proto_maps_full = self.o3_matcher(cache['proto_emb_s4'], rgb_prob, current_probability, out_hw)
        proto_maps_s4 = F.avg_pool2d(proto_maps_full.float(), 4, 4)

        peel_out = cache.get('peel_out')
        w2_full = cache['w2_full'] if peel_out is not None else rgb_prob.float()

        # X1: 空白区对象级找回候选
        blank_out = None
        blank_objs_batch: list[list[dict]] = [[] for _ in range(current_probability.shape[0])]
        blank_boost_full = None
        if self.blank_recovery is not None:
            w2_s4 = peel_out['w2_s4'] if peel_out is not None else F.avg_pool2d(rgb_prob, 4, 4)
            blank_out = self.blank_recovery(proj_feats[0], w2_s4, current_probability, proto_maps_s4)
            blank_objs_batch = self.blank_recovery.propose_blank_objects(
                blank_out, w2_s4, proto_maps_s4, out_hw, max_objects=self.max_blank_objs
            )
            blank_boost_full = self.blank_recovery.build_object_gated_blank_boost(blank_out, blank_objs_batch, out_hw)

        # X2/X3: 2.5x 外扩框相位相关 + 1.25x 紧致框原分辨率 SDF
        inst_add = inst_erase = inst_cov = None
        roi_records: list[dict] = []
        if self.box25_aligner is not None:
            inst_add, inst_erase, inst_cov, roi_records = self._run_box_sdf_pipeline(
                cache=cache,
                current_probability=current_probability,
                peel_prob_full=w2_full.to(current_probability.dtype),
                blank_objs_batch=blank_objs_batch,
            )

        # 汇总附加空间通道
        extras: list[torch.Tensor] = [proto_maps_full]
        if self.use_peeler:
            extras.append(cache['w1_full'].to(current_probability.dtype))
            extras.append(cache['w2_full'].to(current_probability.dtype))
        if self.use_blank_recovery and blank_boost_full is not None:
            extras.append(blank_boost_full.to(current_probability.dtype))
        if self.use_box25_phasecorr and inst_add is not None:
            extras.append(inst_add.to(current_probability.dtype))
            extras.append(inst_erase.to(current_probability.dtype))
            extras.append(inst_cov.to(current_probability.dtype))

        extra_full = torch.cat(extras, dim=1)
        prop_in = torch.cat([dec_full, rgb_prob, current_probability, extra_full], dim=1)

        prop_out = self.proposal_head(prop_in)
        delta_raw = torch.tanh(prop_out[:, :1])
        gate = torch.sigmoid(prop_out[:, 1:2])
        base_logit = prob_to_logit(current_probability, eps=0.02)
        refine_logit = base_logit + (gate.float() * self.logit_scale * delta_raw.float())

        # X1 对象级空白区新建增量（仅在通过对象级裁决的框内释放，框外严格为 0）
        if self.use_blank_recovery and blank_boost_full is not None and not self.use_box25_phasecorr:
            blank_factor = (1.0 - current_probability.float()).clamp(0.0, 1.0)
            refine_logit = refine_logit + 5.0 * blank_factor * blank_boost_full.float()

        # X2/X3 单实例 2.5x PhaseCorr / 1.25x SDF 精画轮廓无冲突残差融合
        if self.inst_canvas_fuse is not None and inst_add is not None:
            base_prob_tmp = torch.sigmoid(refine_logit)
            fuse_in = torch.cat([
                base_prob_tmp,
                inst_add,
                inst_erase,
                inst_cov,
                w2_full.float(),
                current_probability.float(),
            ], dim=1).to(current_probability.dtype)
            fuse_out = self.inst_canvas_fuse(fuse_in).float()
            inst_delta = torch.tanh(fuse_out[:, :1]) * 6.0
            inst_blend = torch.sigmoid(fuse_out[:, 1:2])
            # 显式几何引导项 + 轻量学习残差（对象外 inst_cov=0 自动退回整图精修）
            geom_push = 3.5 * (inst_add - inst_erase)
            cand_logit = refine_logit + inst_cov * (inst_blend * inst_delta + 0.5 * geom_push)
            candidate = torch.sigmoid(cand_logit).to(current_probability.dtype)
        else:
            cand_logit = refine_logit
            refine_target = torch.sigmoid(refine_logit).to(current_probability.dtype)
            candidate = current_probability + gate * (refine_target - current_probability)
            if self.use_blank_recovery and blank_boost_full is not None:
                candidate = torch.sigmoid(cand_logit).to(current_probability.dtype)

        raw_update = candidate - current_probability

        accept_logits = self.accept_head(
            dec_s4=dec_s4.detach() if self.detach_accept_inputs else dec_s4,
            proj_s4=proj_feats[0].detach() if self.detach_accept_inputs else proj_feats[0],
            proj_s8=proj_feats[1].detach() if self.detach_accept_inputs else proj_feats[1],
            proj_s16=proj_feats[2].detach() if self.detach_accept_inputs else proj_feats[2],
            rgb_prob=rgb_prob.detach(),
            current=current_probability.detach(),
            candidate=candidate.detach(),
            history=last_change.detach(),
            extra_full=extra_full.detach(),
        )

        out = {
            'candidate': candidate,
            'candidate_logit': cand_logit,
            'delta': raw_update,
            'gate': gate,
            'accept_logits': accept_logits,
            'rgb_roof_logits': rgb_roof_logits,
        }
        if peel_out is not None:
            out['easy_logits_s4'] = peel_out['easy_logits_s4']
            out['hard_logits_s4'] = peel_out['hard_logits_s4']
        if blank_out is not None:
            out['blank_out'] = blank_out
        if roi_records:
            out['roi_records'] = roi_records
        if 'phys_offset_s4' in cache:
            out['phys_offset_s4'] = cache['phys_offset_s4']
            out['phys_facade_s4'] = cache['phys_facade_s4']
        return out


# =============================================================================
# 统一单实例监督损失（驱动 X2 2.5x 框邻居消歧 + X3 1.25x 紧致框截断 SDF）
# =============================================================================

def compute_roi_box_sdf_loss(
    roi_records: list[dict],
    gt_instances: torch.Tensor,         # [B, H, W] int32
    prior_inst_ids: torch.Tensor | None,  # [B, H, W] int32（每个先验像素对应的原始真值实例 ID，精准匹配大平移建筑）
    reference: torch.Tensor,            # [B, 1, H, W]
    out_hw: tuple[int, int],
    use_tight_sdf: bool = True,
) -> torch.Tensor:
    """利用单栋真值实例 ID 精确监督 2.5x 框单栋粗掩膜（绝不吞并邻居）与 1.25x 紧致框截断 SDF。"""
    if not roi_records:
        return reference.sum() * 0.0
    out_h, out_w = out_hw
    device = reference.device
    gt_np = gt_instances.detach().cpu().numpy()
    pid_np = prior_inst_ids.detach().cpu().numpy() if prior_inst_ids is not None else None

    total_loss = reference.new_zeros((), dtype=torch.float32)
    valid_groups = 0

    for rec in roi_records:
        b = int(rec['batch_idx'])
        boxes_25x = rec['boxes_25x_px']
        tight_boxes = rec['tight_boxes_px']
        coarse_logit = rec['coarse_logit']
        is_blank = rec['is_blank']
        n = boxes_25x.shape[0]
        if n == 0:
            continue

        gt_b = gt_np[b]
        pid_b = pid_np[b] if pid_np is not None else None
        boxes_25x_np = boxes_25x.detach().cpu().numpy()
        tight_np = tight_boxes.detach().cpu().numpy()

        s_c = coarse_logit.shape[-1]
        gt_25x_list = []
        gt_tight_list = []
        valid_mask_list = []

        sdf_out = rec.get('sdf_out')
        s_sdf = sdf_out['phi'].shape[-1] if (use_tight_sdf and sdf_out is not None) else 0

        for i in range(n):
            bx0, by0, bx1, by1 = boxes_25x_np[i]
            ix0, iy0 = max(0, int(round(bx0))), max(0, int(round(by0)))
            ix1, iy1 = min(out_w, int(round(bx1))), min(out_h, int(round(by1)))
            if ix1 <= ix0 or iy1 <= iy0:
                gt_25x_list.append(np.zeros((s_c, s_c), dtype=np.float32))
                if s_sdf > 0:
                    gt_tight_list.append(np.zeros((s_sdf, s_sdf), dtype=np.float32))
                valid_mask_list.append(0.0)
                continue

            # 精准匹配该 ROI 对应的唯一真值单栋 ID（绝不把框内旁边邻居当成正样本！）
            matched_id = 0
            orig_boxes = rec.get('orig_boxes_px')
            if not is_blank[i] and pid_b is not None:
                # 优先在原始紧框内查先验实例对应的真实 ID（哪怕平移 15px 零重叠或 L 形天井也能 100% 精准锁回真身！）
                if orig_boxes is not None and i < len(orig_boxes):
                    ox0, oy0, ox1, oy1 = orig_boxes[i]
                    ox0_i, oy0_i = max(0, int(ox0)), max(0, int(oy0))
                    ox1_i, oy1_i = min(out_w, int(math.ceil(ox1))), min(out_h, int(math.ceil(oy1)))
                    sub_pid = pid_b[oy0_i:oy1_i, ox0_i:ox1_i]
                else:
                    cx_i = int(np.clip(0.5 * (bx0 + bx1), 0, out_w - 1))
                    cy_i = int(np.clip(0.5 * (by0 + by1), 0, out_h - 1))
                    sub_pid = pid_b[max(0, cy_i - 16) : min(out_h, cy_i + 17), max(0, cx_i - 16) : min(out_w, cx_i + 17)]
                nz = sub_pid[sub_pid > 0]
                if nz.size > 0:
                    vals, cnts = np.unique(nz, return_counts=True)
                    matched_id = int(vals[np.argmax(cnts)])
            if matched_id == 0:
                # 空白区找回候选或 fallback：在框中心邻域找覆盖该中心的真值屋顶实例 ID
                cx_i = int(np.clip(0.5 * (bx0 + bx1), 0, out_w - 1))
                cy_i = int(np.clip(0.5 * (by0 + by1), 0, out_h - 1))
                sub_gt = gt_b[max(0, cy_i - 12) : min(out_h, cy_i + 13), max(0, cx_i - 12) : min(out_w, cx_i + 13)]
                nz = sub_gt[sub_gt > 0]
                if nz.size > 0:
                    vals, cnts = np.unique(nz, return_counts=True)
                    matched_id = int(vals[np.argmax(cnts)])

            if matched_id > 0:
                single_gt_crop = (gt_b[iy0:iy1, ix0:ix1] == matched_id).astype(np.float32)
            else:
                # 空白区假阳性候选框：真值全 0（强力教网络抑制空白区误报！）
                single_gt_crop = np.zeros((iy1 - iy0, ix1 - ix0), dtype=np.float32)

            if cv2 is not None:
                g25 = cv2.resize(single_gt_crop, (s_c, s_c), interpolation=cv2.INTER_LINEAR)
            else:
                g25 = F.interpolate(
                    torch.from_numpy(single_gt_crop)[None, None], size=(s_c, s_c), mode='bilinear', align_corners=False
                )[0, 0].numpy()
            gt_25x_list.append((g25 >= 0.5).astype(np.float32))
            valid_mask_list.append(1.0)

            if s_sdf > 0:
                tx0, ty0, tx1, ty1 = tight_np[i]
                jx0, jy0 = max(0, int(round(tx0))), max(0, int(round(ty0)))
                jx1, jy1 = min(out_w, int(round(tx1))), min(out_h, int(round(ty1)))
                if jx1 > jx0 and jy1 > jy0 and matched_id > 0:
                    t_crop = (gt_b[jy0:jy1, jx0:jx1] == matched_id).astype(np.float32)
                    if cv2 is not None:
                        gt_t = cv2.resize(t_crop, (s_sdf, s_sdf), interpolation=cv2.INTER_LINEAR)
                    else:
                        gt_t = F.interpolate(
                            torch.from_numpy(t_crop)[None, None], size=(s_sdf, s_sdf), mode='bilinear', align_corners=False
                        )[0, 0].numpy()
                    gt_tight_list.append((gt_t >= 0.5).astype(np.float32))
                else:
                    gt_tight_list.append(np.zeros((s_sdf, s_sdf), dtype=np.float32))

        vm = torch.tensor(valid_mask_list, device=device, dtype=torch.float32).view(n, 1, 1, 1)
        if vm.sum() < 0.5:
            continue

        # 2.5x 单栋粗掩膜 BCE + Soft-Dice（明确惩罚吞并邻居！）
        gt_25x_t = torch.from_numpy(np.stack(gt_25x_list, axis=0)).unsqueeze(1).to(device=device, dtype=torch.float32)
        c_bce = F.binary_cross_entropy_with_logits(coarse_logit.float(), gt_25x_t, reduction='none')
        # 对邻居所在区域施加 2.5x 负例惩罚，彻底杜绝实例吞并
        c_prob = rec['coarse_prob'].float()
        l_coarse_bce = (c_bce * vm).sum() / (vm.sum() * s_c * s_c).clamp_min(1.0)
        inter = (c_prob * gt_25x_t * vm).flatten(1).sum(1)
        union = ((c_prob + gt_25x_t) * vm).flatten(1).sum(1)
        has_fg = gt_25x_t.flatten(1).sum(1) >= 4.0
        l_coarse_dice = (1.0 - (2.0 * inter[has_fg] + 1e-5) / (union[has_fg] + 1e-5)).mean() if has_fg.any() else coarse_logit.sum() * 0.0
        grp_loss = l_coarse_bce + 0.6 * l_coarse_dice

        # 1.25x 紧致框原分辨率截断 SDF 损失
        if use_tight_sdf and sdf_out is not None and gt_tight_list:
            gt_tight_t = torch.from_numpy(np.stack(gt_tight_list, axis=0)).unsqueeze(1).to(device=device, dtype=torch.float32)
            l_sdf = narrow_band_sdf_loss(
                phi=sdf_out['phi'],
                sdf_prob=sdf_out['sdf_prob'],
                gt_mask_roi=gt_tight_t,
                boxes_px=tight_boxes,
                orig_target_roi=sdf_out['r_orig_target'],
                obj_accept_logit=sdf_out['obj_accept_logit'],
                trunc_px=16.0,
            )
            grp_loss = grp_loss + 1.0 * l_sdf

        total_loss = total_loss + grp_loss
        valid_groups += 1

    if valid_groups == 0:
        return reference.sum() * 0.0
    return total_loss / float(valid_groups)
