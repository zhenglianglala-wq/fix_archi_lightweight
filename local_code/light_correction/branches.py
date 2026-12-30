"""跳出局部最优的 5 条跨范式屋顶纠错新分支核心实现（Branch A / B / C / D / E）。

严格轻量化且 100% 无参考推理：
- Branch A (branch_a_inst_poly): 实例级显式刚体配准 (InstanceRigidRegModule) + 建筑直边正交方向场 (FrameFieldHead)
- Branch B (branch_b_prompt_sam): SAM 风格双向 Prompt-Image 交叉注意力解码器 (TwoWayPromptMaskDecoder) + 训练期 SAM ViT-B 边界蒸馏接口
- Branch C (branch_c_bridge_flow): 坏掩码 -> 真屋顶条件桥接流匹配 (Rectified Bridge Flow, 4步轻量 Euler ODE + 接受头门控)
- Branch D (branch_d_phys3d_distill): BONAI 原生 3D 屋顶-地基偏移矢量 & 立面负类物理辅助监督 + 精度线跨线软标签蒸馏（推理 0 新增开销）
- Branch E (branch_e_triage_zoom_99): 专职 2x 高清局部精修器 (SparseROI2xRefiner) + 不确定度分诊 + 多分支正交集成 + 99% IoU 交付曲线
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

from .model import (
    DEFAULT_ACCEPT_RULE,
    GLLightMambaCorrector,
    accept_permission,
    pad_to_multiple,
    unpad_tensor,
)
from .modules import DSConvBlock, _gn, prob_to_logit


# =============================================================================
# Branch A: 实例级显式刚体配准 + 建筑直边正交方向场 (FrameField)
# =============================================================================

def _roi_align_pure_torch(
    feat: torch.Tensor,
    boxes_norm: torch.Tensor,
    out_size: int = 7,
) -> torch.Tensor:
    """零 torchvision 依赖的可微 ROI-Align（输入单张图特征 [1, C, H, W] 与归一化框 [N, 4] (x0,y0,x1,y1) in [-1,1]）。"""
    n = boxes_norm.shape[0]
    device = feat.device
    steps = torch.linspace(0.0, 1.0, out_size, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(steps, steps, indexing='ij')  # [S, S]
    x0 = boxes_norm[:, 0:1].unsqueeze(-1)
    y0 = boxes_norm[:, 1:2].unsqueeze(-1)
    x1 = boxes_norm[:, 2:3].unsqueeze(-1)
    y1 = boxes_norm[:, 3:4].unsqueeze(-1)
    grid_x = x0 + (x1 - x0) * gx.unsqueeze(0)
    grid_y = y0 + (y1 - y0) * gy.unsqueeze(0)
    grid = torch.stack([grid_x, grid_y], dim=-1)  # [N, S, S, 2]
    feat_rep = feat.float().expand(n, -1, -1, -1)
    return F.grid_sample(feat_rep, grid, mode='bilinear', padding_mode='border', align_corners=True)


class InstanceRigidRegModule(nn.Module):
    """无参考实例级显式刚体配准：将当前掩码拆分为独立屋顶连通域，逐栋预测一致刚体平移 (dx_i, dy_i) 与门控 g_i。"""

    def __init__(
        self,
        global_dim: int = 64,
        prior_ch: int = 16,
        corr_ch: int = 16,
        max_shift_px: float = 16.0,
        max_instances: int = 48,
        roi_size: int = 7,
    ):
        super().__init__()
        self.max_shift_px = float(max_shift_px)
        self.max_instances = int(max_instances)
        self.roi_size = int(roi_size)
        in_ch = global_dim + prior_ch + corr_ch
        self.roi_encoder = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.reg_head = nn.Linear(32, 3)  # [dx_raw, dy_raw, gate_logit]
        nn.init.normal_(self.reg_head.weight, std=0.01)
        with torch.no_grad():
            self.reg_head.bias.copy_(torch.tensor([0.0, 0.0, -2.0]))

    def forward(
        self,
        global_s4: torch.Tensor,
        prior_s4: torch.Tensor,
        corr_feat: torch.Tensor,
        current_prob: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _, out_h, out_w = current_prob.shape
        device = current_prob.device
        feat_s4 = torch.cat([global_s4, prior_s4, corr_feat], dim=1)
        s4_h, s4_w = feat_s4.shape[-2:]

        # 关键提速 2.6x：连通域与膨胀完全下移至 s4 (128x128/256x256，像素量 ÷16！)，彻底消除 CPU 瓶颈
        flow_s4 = torch.zeros((bsz, 2, s4_h, s4_w), device=device, dtype=torch.float32)
        gate_s4 = torch.zeros((bsz, 1, s4_h, s4_w), device=device, dtype=torch.float32)
        cur_s4_np = (F.avg_pool2d(current_prob.detach().float(), 4, 4)[:, 0].cpu().numpy() >= 0.35).astype(np.uint8)

        margin_s4 = 5  # 等效全分辨率 20px 外扩搜索窗
        for b in range(bsz):
            if cv2 is not None:
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cur_s4_np[b], connectivity=8)
                if num_labels <= 1:
                    continue
                valid_ids = [i + 1 for i, a in enumerate(stats[1:, cv2.CC_STAT_AREA]) if a >= 2]
                if not valid_ids:
                    continue
                valid_ids.sort(key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]), reverse=True)
                valid_ids = valid_ids[: self.max_instances]
                bbox_map = {
                    iid: (
                        int(stats[iid, cv2.CC_STAT_LEFT]),
                        int(stats[iid, cv2.CC_STAT_TOP]),
                        int(stats[iid, cv2.CC_STAT_WIDTH]),
                        int(stats[iid, cv2.CC_STAT_HEIGHT]),
                    )
                    for iid in valid_ids
                }
                labels_dil = cv2.dilate(labels.astype(np.float32), np.ones((5, 5), np.uint8), iterations=1).astype(np.int64)
            else:
                labels, n_cc = ndi.label(cur_s4_np[b] > 0)
                num_labels = int(n_cc) + 1
                if num_labels <= 1:
                    continue
                slices = ndi.find_objects(labels)
                cand = []
                bbox_map = {}
                for iid, sl in enumerate(slices, start=1):
                    if sl is None:
                        continue
                    area = int((labels[sl] == iid).sum())
                    if area >= 2:
                        cand.append((area, iid))
                        y0_s, y1_s = sl[0].start, sl[0].stop
                        x0_s, x1_s = sl[1].start, sl[1].stop
                        bbox_map[iid] = (x0_s, y0_s, x1_s - x0_s, y1_s - y0_s)
                if not cand:
                    continue
                cand.sort(key=lambda t: t[0], reverse=True)
                valid_ids = [iid for _, iid in cand[: self.max_instances]]
                labels_dil = ndi.grey_dilation(labels.astype(np.int32), size=(5, 5)).astype(np.int64)

            boxes = []
            for iid in valid_ids:
                x, y, w, h = bbox_map[iid]
                x0 = max(0, x - margin_s4)
                y0 = max(0, y - margin_s4)
                x1 = min(s4_w - 1, x + w + margin_s4)
                y1 = min(s4_h - 1, y + h + margin_s4)
                boxes.append([
                    (x0 / max(s4_w - 1, 1)) * 2.0 - 1.0,
                    (y0 / max(s4_h - 1, 1)) * 2.0 - 1.0,
                    (x1 / max(s4_w - 1, 1)) * 2.0 - 1.0,
                    (y1 / max(s4_h - 1, 1)) * 2.0 - 1.0,
                ])
            boxes_t = torch.tensor(boxes, device=device, dtype=torch.float32)
            roi_feats = _roi_align_pure_torch(feat_s4[b : b + 1], boxes_t, out_size=self.roi_size)
            emb = self.roi_encoder(roi_feats.to(feat_s4.dtype)).flatten(1)
            pred = self.reg_head(emb).float()  # [N, 3]
            dxy = self.max_shift_px * torch.tanh(pred[:, :2])  # [N, 2]
            g = torch.sigmoid(pred[:, 2:3])  # [N, 1]

            lut_dx = torch.zeros((num_labels,), device=device, dtype=torch.float32)
            lut_dy = torch.zeros((num_labels,), device=device, dtype=torch.float32)
            lut_g = torch.zeros((num_labels,), device=device, dtype=torch.float32)
            ids_t = torch.tensor(valid_ids, device=device, dtype=torch.long)
            lut_dx[ids_t] = dxy[:, 0]
            lut_dy[ids_t] = dxy[:, 1]
            lut_g[ids_t] = g[:, 0]

            lab_t = torch.from_numpy(labels_dil).to(device=device, dtype=torch.long).clamp(0, num_labels - 1)
            flow_s4[b, 0] = lut_dx[lab_t]
            flow_s4[b, 1] = lut_dy[lab_t]
            gate_s4[b, 0] = lut_g[lab_t]

        flow_full = F.interpolate(flow_s4, size=(out_h, out_w), mode='bilinear', align_corners=False)
        gate_full = F.interpolate(gate_s4, size=(out_h, out_w), mode='bilinear', align_corners=False)

        ys = torch.linspace(-1.0, 1.0, out_h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, out_w, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        gx = grid_x.unsqueeze(0) - flow_full[:, 0] * (2.0 / max(out_w - 1, 1))
        gy = grid_y.unsqueeze(0) - flow_full[:, 1] * (2.0 / max(out_h - 1, 1))
        grid = torch.stack([gx, gy], dim=-1)
        warped = F.grid_sample(current_prob.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        aligned = (current_prob.float() + gate_full * (warped - current_prob.float())).clamp(0.0, 1.0)
        return aligned.to(current_prob.dtype), flow_s4, gate_s4


class FrameFieldHead(nn.Module):
    """建筑直边正交方向场辅助头（参考 Frame Field Learning，预测对 90° 拐角旋转不变的 (c0, c2) 复数场）。"""

    def __init__(self, img_dim: int = 64):
        super().__init__()
        self.head = nn.Sequential(
            DSConvBlock(img_dim, 32),
            nn.Conv2d(32, 4, 1),  # [c0_re, c0_im, c2_re, c2_im]
        )

    def forward(self, proj_s4: torch.Tensor, out_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        ff_s4 = torch.tanh(self.head(proj_s4).float())  # [B, 4, H/4, W/4]
        # 提炼 2 通道几何响应：方向场能量幅值 + 正交一致性响应
        c0_mag = (ff_s4[:, 0:1] ** 2 + ff_s4[:, 1:2] ** 2 + 1e-6).sqrt()
        c2_mag = (ff_s4[:, 2:3] ** 2 + ff_s4[:, 3:4] ** 2 + 1e-6).sqrt()
        ff_feat = F.interpolate(torch.cat([c0_mag, c2_mag], dim=1), size=out_hw, mode='bilinear', align_corners=False)
        return ff_s4, ff_feat


def frame_field_alignment_loss(ff_s4: torch.Tensor, reference: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """利用参考屋顶边界 Sobel 梯度自动构造 90° 不变方向场真值（零额外人工标注）。"""
    ref_s4 = F.avg_pool2d(reference.float(), kernel_size=4, stride=4)
    val_s4 = (F.avg_pool2d(valid.float(), kernel_size=4, stride=4) > 0.5).float()
    gx = F.pad(ref_s4[:, :, :, 1:] - ref_s4[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(ref_s4[:, :, 1:, :] - ref_s4[:, :, :-1, :], (0, 0, 0, 1))
    grad_mag = (gx ** 2 + gy ** 2 + 1e-6).sqrt()
    edge_w = ((grad_mag > 0.08).float() * val_s4)
    if edge_w.sum() < 1.0:
        return ff_s4.sum() * 0.0
    # 沿边界切线方向 theta = atan2(-gx, gy)，构造 4-RoSy 不变目标 c0* = -exp(i*4*theta)
    theta = torch.atan2(-gx, gy + 1e-6)
    c0_re_t = -torch.cos(4.0 * theta)
    c0_im_t = -torch.sin(4.0 * theta)
    loss_c0 = ((ff_s4[:, 0:1] - c0_re_t) ** 2 + (ff_s4[:, 1:2] - c0_im_t) ** 2)
    loss_c2 = (ff_s4[:, 2:3] ** 2 + ff_s4[:, 3:4] ** 2)
    return ((loss_c0 + 0.25 * loss_c2) * edge_w).sum() / edge_w.sum().clamp_min(1.0)


class BranchAInstPolyCorrector(GLLightMambaCorrector):
    """分支 A：在轻量化双骨干 + O3 基础上，加入实例级显式刚体配准 + 建筑直边正交方向场。"""

    def __init__(self, **kwargs):
        kwargs.setdefault('backbone_mode', 'lite')
        kwargs.setdefault('use_local_branch', True)
        kwargs.setdefault('use_o3_prototype', True)
        kwargs.setdefault('use_o4_geo_accept', True)
        kwargs['use_shift_warp'] = False
        super().__init__(**kwargs)
        self.inst_reg = InstanceRigidRegModule(global_dim=self.neck_dim, prior_ch=16, corr_ch=16)
        self.frame_field_head = FrameFieldHead(img_dim=self.neck_dim)
        # 扩展 proposal_head 与 accept_head 接收 inst_aligned(1) + ff_feat(2) = +3 通道
        old_prop_in = self.proposal_head[0].in_channels
        self.proposal_head[0] = nn.Conv2d(old_prop_in + 3, 16, 1, bias=False)
        old_acc_in = self.accept_head.classifier[0].in_channels
        self.accept_head.classifier[0] = nn.Conv2d(old_acc_in + 3, 24, 1, bias=False)

    def encode_rgb(self, rgb: torch.Tensor) -> dict:
        cache = super().encode_rgb(rgb)
        ff_s4, ff_feat = self.frame_field_head(cache['proj_feats'][0], cache['out_hw'])
        cache['ff_s4'] = ff_s4
        cache['ff_feat'] = ff_feat
        return cache

    def step_with_cached_rgb(self, cache: dict, current_probability: torch.Tensor, last_change: torch.Tensor) -> dict:
        out_hw = cache['out_hw']
        proj_feats = list(cache['proj_feats'])
        enh_cached = cache['enh_cached']
        rgb_roof_logits = cache['rgb_roof_logits']
        rgb_prob = torch.sigmoid(rgb_roof_logits.detach())

        prior_in = torch.cat([current_probability, last_change], dim=1)
        prior_s2, prior_s4_to_s32 = self.prior_encoder(prior_in)
        local_s2, enhanced_s4, corr_feat = self.local_branch.forward_step(
            l_rgb_s2=cache['l_rgb_s2'],
            l_rgb_s4=cache['l_rgb_s4'],
            prior_s2=prior_s2,
            prior_s4=prior_s4_to_s32[0],
            global_s4=proj_feats[0],
            rgb_prob=rgb_prob,
            current_prob=current_probability,
        )
        proj_feats[0] = enhanced_s4

        aligned_prob, warp_flow, warp_gate = self.inst_reg(proj_feats[0], prior_s4_to_s32[0], corr_feat, current_probability)

        dec_s4, dec_full = self.neck_decoder.decode(
            proj_feats=proj_feats,
            enh_cached=enh_cached,
            prior_feats_s4_to_s32=prior_s4_to_s32,
            out_hw=out_hw,
            local_s2=local_s2,
            raw_rgb_full=cache.get('norm_rgb'),
            current_full=aligned_prob,
        )

        extras = []
        if self.o2_head is not None:
            extras.append(cache['center_pred'].detach())
            extras.append(cache['fg_map'].detach())
        if self.o3_matcher is not None:
            extras.append(self.o3_matcher(cache['proto_emb_s4'], rgb_prob, aligned_prob, out_hw))
        extras.append(aligned_prob)
        extras.append(cache['ff_feat'].to(current_probability.dtype))
        extra_full = torch.cat(extras, dim=1)

        prop_in = torch.cat([dec_full, rgb_prob, current_probability, extra_full], dim=1)
        prop_out = self.proposal_head(prop_in)
        delta_raw = torch.tanh(prop_out[:, :1])
        gate = torch.sigmoid(prop_out[:, 1:2])
        base_logit = prob_to_logit(aligned_prob, eps=0.02)
        refine_logit = base_logit + (gate.float() * self.logit_scale * delta_raw.float())
        refine_target = torch.sigmoid(refine_logit).to(current_probability.dtype)
        candidate = aligned_prob + gate * (refine_target - aligned_prob)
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
            'candidate_logit': refine_logit,
            'delta': raw_update,
            'gate': gate,
            'accept_logits': accept_logits,
            'rgb_roof_logits': rgb_roof_logits,
            'warp_flow': warp_flow,
            'warp_gate': warp_gate,
            'ff_s4': cache['ff_s4'],
        }
        if cache.get('center_pred') is not None:
            out['center_pred'] = cache['center_pred']
        return out


# =============================================================================
# Branch B: Prompt-Driven 轻量 SAM 双向交叉注意力解码器 + SAM ViT-B 蒸馏接口
# =============================================================================

class TwoWayAttentionBlock(nn.Module):
    """SAM 风格轻量双向注意力块（Prompt Token <-> Image Token 全局双向交互）。"""

    def __init__(self, dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_t2i = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.norm3 = nn.LayerNorm(dim)
        self.cross_i2t = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm4 = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor, image_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = tokens + self.self_attn(tokens, tokens, tokens, need_weights=False)[0]
        t = self.norm1(t)
        t = t + self.cross_t2i(t, image_tokens, image_tokens, need_weights=False)[0]
        t = self.norm2(t)
        t = t + self.mlp(t)
        t = self.norm3(t)
        img = image_tokens + self.cross_i2t(image_tokens, t, t, need_weights=False)[0]
        img = self.norm4(img)
        return t, img


class TwoWayPromptMaskDecoder(nn.Module):
    """轻量 SAM 风格 Prompt 驱动掩码解码器（自动抽前景屋顶 Prompt + 空白区疑似漏标 Prompt + 双向交叉注意力）。"""

    def __init__(self, dim: int = 64, k_pos: int = 12, k_miss: int = 8):
        super().__init__()
        self.dim = dim
        self.k_pos = k_pos
        self.k_miss = k_miss
        self.pos_type = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.miss_type = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.global_queries = nn.Parameter(torch.randn(1, 4, dim) * 0.02)  # [roof_q, bg_q, detail_q1, detail_q2]
        self.coord_mlp = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([TwoWayAttentionBlock(dim, num_heads=4) for _ in range(2)])
        self.mask_proj = nn.Linear(dim, dim)
        self.out_norm = _gn(4)
        self.sam_distill_proj = nn.Conv2d(dim, 256, 1)  # 仅训练期对齐 SAM ViT-B 256ch 特征

    def _extract_topk_tokens(
        self, score_s16: torch.Tensor, feat_s16: torch.Tensor, k: int, type_emb: torch.Tensor
    ) -> torch.Tensor:
        bsz, c, h, w = feat_s16.shape
        flat_s = score_s16.flatten(1)  # [B, HW]
        kk = min(k, flat_s.shape[1])
        top_vals, top_idx = torch.topk(flat_s, k=kk, dim=1)
        flat_f = feat_s16.flatten(2).transpose(1, 2)  # [B, HW, C]
        gathered = torch.gather(flat_f, 1, top_idx.unsqueeze(-1).expand(-1, -1, c))
        ys = (top_idx // w).float() / max(h - 1, 1) * 2.0 - 1.0
        xs = (top_idx % w).float() / max(w - 1, 1) * 2.0 - 1.0
        coords = torch.stack([xs, ys, torch.sin(math.pi * xs), torch.cos(math.pi * ys)], dim=-1)
        pe = self.coord_mlp(coords).to(gathered.dtype)
        return (gathered + pe + type_emb) * top_vals.unsqueeze(-1).clamp(0.1, 1.0).to(gathered.dtype)

    def forward(
        self,
        proj_s4: torch.Tensor,
        proj_s16: torch.Tensor,
        rgb_prob: torch.Tensor,
        current_prob: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, c, h16, w16 = proj_s16.shape
        cur_s16 = F.avg_pool2d(current_prob.float(), 16, 16)
        rgb_s16 = F.avg_pool2d(rgb_prob.float(), 16, 16)
        pos_score = cur_s16[:, 0]
        miss_score = (1.0 - cur_s16[:, 0]) * rgb_s16[:, 0]

        tok_pos = self._extract_topk_tokens(pos_score, proj_s16, self.k_pos, self.pos_type)
        tok_miss = self._extract_topk_tokens(miss_score, proj_s16, self.k_miss, self.miss_type)
        tok_glob = self.global_queries.expand(bsz, -1, -1).to(proj_s16.dtype)
        tokens = torch.cat([tok_glob, tok_pos, tok_miss], dim=1)  # [B, 4+Kpos+Kmiss, C]

        img_tok = proj_s16.flatten(2).transpose(1, 2)
        for blk in self.blocks:
            tokens, img_tok = blk(tokens, img_tok)

        # 用前 4 个全局语义掩码 Query 与高分 proj_s4 做动态点积生成 4 通道 Prompt-Mask 响应
        q_masks = self.mask_proj(tokens[:, :4, :]).float()  # [B, 4, C]
        p4_f = proj_s4.float()
        resp_s4 = torch.einsum('bqc,bchw->bqhw', q_masks, p4_f) / math.sqrt(self.dim)
        resp_s4 = self.out_norm(resp_s4)
        resp_full = F.interpolate(resp_s4, size=out_hw, mode='bilinear', align_corners=False)
        img_s16_upd = img_tok.transpose(1, 2).reshape(bsz, c, h16, w16)
        return resp_full.to(current_prob.dtype), img_s16_upd


class BranchBPromptSAMCorrector(GLLightMambaCorrector):
    """分支 B：轻量 SAM 双向 Prompt 交叉注意力屋顶纠错模型（支持训练期 SAM ViT-B 边界特征蒸馏）。"""

    def __init__(self, **kwargs):
        kwargs.setdefault('backbone_mode', 'lite')
        kwargs.setdefault('use_local_branch', True)
        kwargs.setdefault('use_o3_prototype', True)
        kwargs.setdefault('use_o4_geo_accept', True)
        super().__init__(**kwargs)
        self.prompt_decoder = TwoWayPromptMaskDecoder(dim=self.neck_dim, k_pos=12, k_miss=8)
        old_prop_in = self.proposal_head[0].in_channels
        self.proposal_head[0] = nn.Conv2d(old_prop_in + 4, 16, 1, bias=False)
        old_acc_in = self.accept_head.classifier[0].in_channels
        self.accept_head.classifier[0] = nn.Conv2d(old_acc_in + 4, 24, 1, bias=False)

    def encode_rgb(self, rgb: torch.Tensor) -> dict:
        cache = super().encode_rgb(rgb)
        cache['sam_distill_s16'] = self.prompt_decoder.sam_distill_proj(cache['proj_feats'][2])
        return cache

    def step_with_cached_rgb(self, cache: dict, current_probability: torch.Tensor, last_change: torch.Tensor) -> dict:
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

        prompt_resp, s16_upd = self.prompt_decoder(proj_feats[0], proj_feats[2], rgb_prob, current_probability, out_hw)
        proj_feats[2] = s16_upd

        dec_s4, dec_full = self.neck_decoder.decode(
            proj_feats=proj_feats,
            enh_cached=enh_cached,
            prior_feats_s4_to_s32=prior_s4_to_s32,
            out_hw=out_hw,
            local_s2=local_s2,
            raw_rgb_full=cache.get('norm_rgb'),
            current_full=current_probability,
        )

        extras = []
        if self.o2_head is not None:
            extras.append(cache['center_pred'].detach())
            extras.append(cache['fg_map'].detach())
        if self.o3_matcher is not None:
            extras.append(self.o3_matcher(cache['proto_emb_s4'], rgb_prob, current_probability, out_hw))
        extras.append(prompt_resp)
        extra_full = torch.cat(extras, dim=1)

        prop_in = torch.cat([dec_full, rgb_prob, current_probability, extra_full], dim=1)
        prop_out = self.proposal_head(prop_in)
        delta_raw = torch.tanh(prop_out[:, :1])
        gate = torch.sigmoid(prop_out[:, 1:2])
        base_logit = prob_to_logit(current_probability, eps=0.02)
        refine_logit = base_logit + (gate.float() * self.logit_scale * delta_raw.float())
        refine_target = torch.sigmoid(refine_logit).to(current_probability.dtype)
        candidate = current_probability + gate * (refine_target - current_probability)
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
            'candidate_logit': refine_logit,
            'delta': raw_update,
            'gate': gate,
            'accept_logits': accept_logits,
            'rgb_roof_logits': rgb_roof_logits,
            'sam_distill_s16': cache['sam_distill_s16'],
        }
        if cache.get('center_pred') is not None:
            out['center_pred'] = cache['center_pred']
        return out


# =============================================================================
# Branch C: 坏掩码 -> 真屋顶 条件桥接流匹配 (Rectified Bridge Flow)
# =============================================================================

class SinusoidalTimeFiLM(nn.Module):
    """时间步 t in [0,1] 的正弦编码 + FiLM 通道调制。"""

    def __init__(self, channels: int = 16, emb_dim: int = 32):
        super().__init__()
        self.emb_dim = emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(inplace=True),
            nn.Linear(emb_dim, channels * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        half = self.emb_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=feat.device, dtype=torch.float32) / max(half - 1, 1))
        ang = t.float().view(-1, 1) * freqs.unsqueeze(0) * 10.0
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        gb = self.mlp(emb).to(feat.dtype)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class BranchCBridgeFlowCorrector(GLLightMambaCorrector):
    """分支 C：坏掩码 -> 真屋顶条件桥接流匹配（4 步轻量 Euler ODE 复用图像缓存 + O4-Lite 接受头门控）。"""

    def __init__(self, flow_steps: int = 4, **kwargs):
        kwargs.setdefault('backbone_mode', 'lite')
        kwargs.setdefault('use_local_branch', True)
        kwargs.setdefault('use_o3_prototype', True)
        kwargs.setdefault('use_o4_geo_accept', True)
        super().__init__(**kwargs)
        self.flow_steps = int(flow_steps)
        self.time_film = SinusoidalTimeFiLM(channels=16, emb_dim=32)
        in_ch = self.proposal_head[0].in_channels + 1  # + x_0 初始锚点参考
        self.velocity_head = nn.Sequential(
            nn.Conv2d(in_ch, 24, 1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 24, 3, padding=1, groups=24, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.normal_(self.velocity_head[-1].weight, std=0.02)
        nn.init.zeros_(self.velocity_head[-1].bias)

    def predict_velocity(
        self,
        cache: dict,
        x_t: torch.Tensor,
        x_0: torch.Tensor,
        t_val: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor | None]:
        out_hw = cache['out_hw']
        proj_feats = list(cache['proj_feats'])
        enh_cached = cache['enh_cached']
        rgb_prob = torch.sigmoid(cache['rgb_roof_logits'].detach())

        prior_in = torch.cat([x_t, x_t - x_0], dim=1)
        prior_s2, prior_s4_to_s32 = self.prior_encoder(prior_in)
        local_s2, enhanced_s4, _ = self.local_branch.forward_step(
            l_rgb_s2=cache['l_rgb_s2'],
            l_rgb_s4=cache['l_rgb_s4'],
            prior_s2=prior_s2,
            prior_s4=prior_s4_to_s32[0],
            global_s4=proj_feats[0],
            rgb_prob=rgb_prob,
            current_prob=x_t,
        )
        proj_feats[0] = enhanced_s4

        dec_s4, dec_full = self.neck_decoder.decode(
            proj_feats=proj_feats,
            enh_cached=enh_cached,
            prior_feats_s4_to_s32=prior_s4_to_s32,
            out_hw=out_hw,
            local_s2=local_s2,
            raw_rgb_full=cache.get('norm_rgb'),
            current_full=x_t,
        )
        dec_full = self.time_film(dec_full, t_val)

        extras = []
        if self.o3_matcher is not None:
            extras.append(self.o3_matcher(cache['proto_emb_s4'], rgb_prob, x_t, out_hw))
        extra_full = torch.cat(extras, dim=1) if extras else None
        vel_in = torch.cat([dec_full, rgb_prob, x_t, x_0, *extras], dim=1)
        vel = 2.0 * torch.tanh(self.velocity_head(vel_in).float())  # v in [-2, 2]
        return vel, dec_s4, proj_feats, extra_full

    def step_with_cached_rgb(self, cache: dict, current_probability: torch.Tensor, last_change: torch.Tensor) -> dict:
        """推理/接受头阶段：执行 flow_steps 步极轻 Euler ODE 积分，输出终点候选与接受头判别。"""
        bsz = current_probability.shape[0]
        device = current_probability.device
        x_t = current_probability
        dt = 1.0 / max(self.flow_steps, 1)
        dec_s4 = proj_feats = extra_full = None
        for k in range(self.flow_steps):
            t_val = torch.full((bsz,), float(k) * dt, device=device, dtype=torch.float32)
            vel, dec_s4, proj_feats, extra_full = self.predict_velocity(cache, x_t, current_probability, t_val)
            x_t = (x_t.float() + dt * vel).clamp(0.0, 1.0).to(current_probability.dtype)

        candidate = x_t
        cand_logit = prob_to_logit(candidate.float(), eps=1e-4)
        rgb_prob = torch.sigmoid(cache['rgb_roof_logits'].detach())
        accept_logits = self.accept_head(
            dec_s4=dec_s4.detach() if self.detach_accept_inputs else dec_s4,
            proj_s4=proj_feats[0].detach() if self.detach_accept_inputs else proj_feats[0],
            proj_s8=proj_feats[1].detach() if self.detach_accept_inputs else proj_feats[1],
            proj_s16=proj_feats[2].detach() if self.detach_accept_inputs else proj_feats[2],
            rgb_prob=rgb_prob.detach(),
            current=current_probability.detach(),
            candidate=candidate.detach(),
            history=last_change.detach(),
            extra_full=extra_full.detach() if extra_full is not None else None,
        )
        return {
            'candidate': candidate,
            'candidate_logit': cand_logit,
            'delta': candidate - current_probability,
            'gate': torch.ones_like(candidate),
            'accept_logits': accept_logits,
            'rgb_roof_logits': cache['rgb_roof_logits'],
        }


# =============================================================================
# Branch D: BONAI 原生 3D 偏移矢量物理监督 + 精度线跨线蒸馏 (0 推理开销)
# =============================================================================

class BranchDPhys3DDistillCorrector(GLLightMambaCorrector):
    """分支 D：在标准轻量化模型上挂载训练期 3D 物理偏移矢量 + 纯立面负类辅助头（推理时不执行、0 额外开销）。"""

    def __init__(self, **kwargs):
        kwargs.setdefault('backbone_mode', 'lite')
        kwargs.setdefault('use_local_branch', True)
        kwargs.setdefault('use_o3_prototype', True)
        kwargs.setdefault('use_shift_warp', True)
        kwargs.setdefault('use_o4_geo_accept', True)
        super().__init__(**kwargs)
        # 仅训练期激活的物理辅助头：预测屋顶->地基偏移矢量 (ox, oy) 及纯侧立面/地基负区
        self.phys_offset_head = nn.Sequential(DSConvBlock(self.neck_dim, 32), nn.Conv2d(32, 2, 1))
        self.phys_facade_head = nn.Sequential(DSConvBlock(self.neck_dim, 32), nn.Conv2d(32, 1, 1))

    def encode_rgb(self, rgb: torch.Tensor) -> dict:
        cache = super().encode_rgb(rgb)
        if self.training:
            p4 = cache['proj_feats'][0]
            cache['phys_offset_s4'] = self.phys_offset_head(p4)  # [B, 2, H/4, W/4]
            cache['phys_facade_s4'] = self.phys_facade_head(p4)  # [B, 1, H/4, W/4]
        return cache

    def step_with_cached_rgb(self, cache: dict, current_probability: torch.Tensor, last_change: torch.Tensor) -> dict:
        out = super().step_with_cached_rgb(cache, current_probability, last_change)
        if 'phys_offset_s4' in cache:
            out['phys_offset_s4'] = cache['phys_offset_s4']
            out['phys_facade_s4'] = cache['phys_facade_s4']
        return out


# =============================================================================
# Branch E: 专职 2x 高清局部 ROI 精修器 + 不确定度分诊 + 99% IoU 交付闭环曲线
# =============================================================================

class SparseROI2xRefiner(nn.Module):
    """极轻量专职 2x 高清局部精修网络（~1.1M 参数，输入 256x256 = 128x128 区域 2x 放大，等效 1px 步长）。"""

    def __init__(self, in_ch: int = 6, base_ch: int = 32):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1, bias=False),
            _gn(base_ch),
            nn.SiLU(inplace=True),
            DSConvBlock(base_ch, base_ch),
        )
        self.enc2 = nn.Sequential(DSConvBlock(base_ch, base_ch * 2, stride=2), DSConvBlock(base_ch * 2, base_ch * 2))
        self.enc3 = nn.Sequential(DSConvBlock(base_ch * 2, base_ch * 4, stride=2), DSConvBlock(base_ch * 4, base_ch * 4))
        self.enc4 = nn.Sequential(DSConvBlock(base_ch * 4, base_ch * 4, stride=2), DSConvBlock(base_ch * 4, base_ch * 4))
        self.dec3 = DSConvBlock(base_ch * 8, base_ch * 2)
        self.dec2 = DSConvBlock(base_ch * 4, base_ch)
        self.dec1 = nn.Sequential(DSConvBlock(base_ch * 2, base_ch), nn.Conv2d(base_ch, 2, 1))
        nn.init.normal_(self.dec1[-1].weight, std=0.02)
        with torch.no_grad():
            self.dec1[-1].bias.copy_(torch.tensor([0.0, -2.0]))

    def forward(
        self, rgb_2x: torch.Tensor, coarse_2x: torch.Tensor, init_2x: torch.Tensor, rgb_prob_2x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([rgb_2x, coarse_2x, init_2x, rgb_prob_2x], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d3 = self.dec3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode='bilinear', align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode='bilinear', align_corners=False), e2], dim=1))
        out = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False), e1], dim=1))
        delta = torch.tanh(out[:, :1].float()) * 6.0
        gate = torch.sigmoid(out[:, 1:2].float())
        logit = prob_to_logit(coarse_2x.float(), eps=0.02) + gate * delta
        prob = torch.sigmoid(logit).to(coarse_2x.dtype)
        return prob, logit


@torch.no_grad()
def apply_sparse_roi_2x_refinement(
    refiner: SparseROI2xRefiner,
    rgb: torch.Tensor,
    coarse_prob: torch.Tensor,
    init_prob: torch.Tensor,
    rgb_prob: torch.Tensor,
    top_k: int = 6,
    roi_hw: int = 128,
    min_uncertainty: float = 0.03,
) -> torch.Tensor:
    """分诊并仅对全图最不确定的 Top-K 个 128x128 局部块做 2x 高清放大精修，汉宁窗软融回原图。"""
    bsz, _, h, w = coarse_prob.shape
    device = coarse_prob.device
    out_prob = coarse_prob.clone()
    if h < roi_hw or w < roi_hw or top_k <= 0:
        return out_prob

    # 不确定度图 = 预测熵代理 4p(1-p) + 与初稿差异幅度
    unc = (4.0 * coarse_prob.float() * (1.0 - coarse_prob.float()) + 0.5 * (coarse_prob.float() - init_prob.float()).abs())
    stride = roi_hw // 2
    scores = F.avg_pool2d(unc, kernel_size=roi_hw, stride=stride)  # [B, 1, Gy, Gx]
    gy, gx = scores.shape[-2:]

    # 2D 汉宁窗软融合，消除贴回边界接缝
    w1d = torch.hann_window(roi_hw, device=device, dtype=torch.float32).clamp_min(0.05)
    win = (w1d[:, None] * w1d[None, :])[None, None]  # [1, 1, R, R]

    for b in range(bsz):
        s_flat = scores[b, 0].flatten()
        order = torch.argsort(s_flat, descending=True)
        chosen = []
        for idx in order.tolist():
            if float(s_flat[idx].item()) < min_uncertainty:
                break
            iy, ix = divmod(idx, gx)
            y0, x0 = iy * stride, ix * stride
            # 简单 NMS 避免强重叠
            if any(abs(y0 - py) < roi_hw * 0.6 and abs(x0 - px) < roi_hw * 0.6 for py, px in chosen):
                continue
            chosen.append((y0, x0))
            if len(chosen) >= top_k:
                break
        if not chosen:
            continue

        rgb_crops = torch.cat([rgb[b : b + 1, :, y0 : y0 + roi_hw, x0 : x0 + roi_hw] for y0, x0 in chosen], dim=0)
        crs_crops = torch.cat([coarse_prob[b : b + 1, :, y0 : y0 + roi_hw, x0 : x0 + roi_hw] for y0, x0 in chosen], dim=0)
        ini_crops = torch.cat([init_prob[b : b + 1, :, y0 : y0 + roi_hw, x0 : x0 + roi_hw] for y0, x0 in chosen], dim=0)
        rpr_crops = torch.cat([rgb_prob[b : b + 1, :, y0 : y0 + roi_hw, x0 : x0 + roi_hw] for y0, x0 in chosen], dim=0)

        up_sz = (roi_hw * 2, roi_hw * 2)
        ref_2x, _ = refiner(
            F.interpolate(rgb_crops, size=up_sz, mode='bilinear', align_corners=False),
            F.interpolate(crs_crops, size=up_sz, mode='bilinear', align_corners=False),
            F.interpolate(ini_crops, size=up_sz, mode='bilinear', align_corners=False),
            F.interpolate(rpr_crops, size=up_sz, mode='bilinear', align_corners=False),
        )
        ref_1x = F.interpolate(ref_2x.float(), size=(roi_hw, roi_hw), mode='bilinear', align_corners=False)

        num = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
        den = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
        for k_i, (y0, x0) in enumerate(chosen):
            num[:, :, y0 : y0 + roi_hw, x0 : x0 + roi_hw] += ref_1x[k_i : k_i + 1] * win
            den[:, :, y0 : y0 + roi_hw, x0 : x0 + roi_hw] += win
        mask = den > 0
        blended = torch.where(mask, num / den.clamp_min(1e-6), out_prob[b : b + 1].float())
        out_prob[b : b + 1] = blended.to(out_prob.dtype)
    return out_prob


def compute_oracle_review_curve(
    pred_probs: list[np.ndarray],
    refs: list[np.ndarray],
    valids: list[np.ndarray],
    tile_size: int = 128,
    review_fracs: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30),
) -> dict:
    """量化 99% IoU 交付闭环曲线：按 128x128 局部不确定度排序，统计人工复核 Top-p% 难区后的交付 IoU。"""
    tiles = []  # (unc_score, tp, fp, fn, gt_pos)
    for prob, ref, val in zip(pred_probs, refs, valids):
        h, w = prob.shape
        pred_b = (prob >= 0.5) & val
        ref_b = (ref >= 0.5) & val
        unc = 4.0 * prob * (1.0 - prob)
        for y0 in range(0, h, tile_size):
            for x0 in range(0, w, tile_size):
                p_t = pred_b[y0 : y0 + tile_size, x0 : x0 + tile_size]
                r_t = ref_b[y0 : y0 + tile_size, x0 : x0 + tile_size]
                v_t = val[y0 : y0 + tile_size, x0 : x0 + tile_size]
                if not v_t.any():
                    continue
                u_score = float(unc[y0 : y0 + tile_size, x0 : x0 + tile_size][v_t].mean())
                tp = int((p_t & r_t).sum())
                fp = int((p_t & (~r_t)).sum())
                fn = int(((~p_t) & r_t).sum())
                gt_pos = int(r_t.sum())
                tiles.append((u_score, tp, fp, fn, gt_pos))

    if not tiles:
        return {}
    tiles.sort(key=lambda x: x[0], reverse=True)
    n_tiles = len(tiles)
    tot_tp = sum(t[1] for t in tiles)
    tot_fp = sum(t[2] for t in tiles)
    tot_fn = sum(t[3] for t in tiles)

    curve = {}
    for frac in review_fracs:
        k = int(round(n_tiles * frac))
        # 复核前 k 个最不确定区块后，其 fp/fn 归零、tp 变为 gt_pos
        rev_tp = tot_tp + sum(t[4] - t[1] for t in tiles[:k])
        rev_fp = tot_fp - sum(t[2] for t in tiles[:k])
        rev_fn = tot_fn - sum(t[3] for t in tiles[:k])
        iou = rev_tp / max(rev_tp + rev_fp + rev_fn, 1)
        curve[f'review_{int(round(frac * 100)):02d}pct_iou'] = round(iou * 100.0, 2)

    # 精确计算首次达到 90% / 95% / 98% / 99% IoU 所需最小人工复核比例
    targets = {90: None, 95: None, 98: None, 99: None}
    cur_tp, cur_fp, cur_fn = tot_tp, tot_fp, tot_fn
    for idx in range(n_tiles + 1):
        iou_pct = (cur_tp / max(cur_tp + cur_fp + cur_fn, 1)) * 100.0
        for tg in targets:
            if targets[tg] is None and iou_pct >= tg:
                targets[tg] = round((idx / n_tiles) * 100.0, 2)
        if idx < n_tiles:
            _, tp, fp, fn, gt_pos = tiles[idx]
            cur_tp += (gt_pos - tp)
            cur_fp -= fp
            cur_fn -= fn

    return {
        'tile_size': tile_size,
        'total_tiles': n_tiles,
        'curve': curve,
        'min_review_pct_for_target_iou': {f'iou_{k}': v for k, v in targets.items()},
    }
