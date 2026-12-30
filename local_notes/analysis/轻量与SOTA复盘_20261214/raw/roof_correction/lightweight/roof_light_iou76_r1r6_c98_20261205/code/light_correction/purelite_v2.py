"""PureLite-V2: 严格轻量化（Lite-VMamba-T, 15.7M–16.3M）纯无蒸馏屋顶标注纠错统一架构（P1 -> P4）。

核心原则：
- 全程锁死轻量主骨干 Lite-VMamba-T，零外部大模型、零蒸馏、零教师模型；
- 100% 仅使用 BONAI / WHU / Inria 公开屋顶与建筑多边形标注独立训练，推理 100% 无参考；
- 严格单模块递增：
  - P1 (p1_peel_prompt_phys3d): 两层软背景剥离 (25% 底线 + 在线 4x 硬负例挖掘) + 轻量双向 Prompt 交叉注意力 + BONAI 公开 3D 屋顶-地基几何辅助监督（推理 0 参数）
  - P2 (p2_blank_whole_recover): P1 + 全图整栋随机抹除自监督找回 + O3 图内范例对象级门控（严禁无门控全图软并集）
  - P3 (p3_box25_phasecorr_sdf): P2 + 稀疏触发对象级 2.5x 外扩框 2D FFT 相位相关刚性锁位（三通道邻居消歧）-> 1.25x 紧致框原分辨率 ±16px 截断 SDF 轮廓校准 + 对象级采纳门控
  - P4 (p4_multiscale_768_ft): P3 + 多尺度缩放增强 (0.75x–1.25x) + 768x768 高清短程微调（消除 512->1024 尺度退化，0 新增参数与延迟）
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .branches import TwoWayAttentionBlock, _roi_align_pure_torch
from .model import GLLightMambaCorrector
from .modules import DSConvBlock, _gn, prob_to_logit
from .roofpeel_boxsdf import (
    BlankRoofRecoveryHead,
    Box25xPhaseCorrAligner,
    TightBoxTruncatedSDFHead,
    TwoLayerSoftBackgroundPeeler,
    _boxes_px_to_norm,
    _expand_square_box,
    _extract_instances_s4,
    blank_recovery_loss,
    compute_roi_box_sdf_loss,
    two_layer_peel_loss,
)


class PureTwoWayPromptDecoder(nn.Module):
    """纯轻量双向 Prompt-Image 交叉注意力解码器（+0.15M 参数，0 外部教师依赖）。

    从当前已有屋顶与空白区高分屋顶自动提取稀疏 Prompt Token，在 s16 特征图上做 2 层双向全局交互，
    输出 4 通道全分辨率屋顶/背景/边缘空间响应图。
    """

    def __init__(self, dim: int = 64, k_pos: int = 12, k_miss: int = 8):
        super().__init__()
        self.dim = int(dim)
        self.k_pos = int(k_pos)
        self.k_miss = int(k_miss)
        self.pos_type = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.miss_type = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.global_queries = nn.Parameter(torch.randn(1, 4, dim) * 0.02)
        self.coord_mlp = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([TwoWayAttentionBlock(dim, num_heads=4) for _ in range(2)])
        self.mask_proj = nn.Linear(dim, dim)
        self.out_norm = _gn(4)

    def _extract_topk_tokens(
        self, score_s16: torch.Tensor, feat_s16: torch.Tensor, k: int, type_emb: torch.Tensor
    ) -> torch.Tensor:
        bsz, c, h, w = feat_s16.shape
        flat_s = score_s16.flatten(1)
        kk = min(k, flat_s.shape[1])
        top_vals, top_idx = torch.topk(flat_s, k=kk, dim=1)
        flat_f = feat_s16.flatten(2).transpose(1, 2)
        gathered = torch.gather(flat_f, 1, top_idx.unsqueeze(-1).expand(-1, -1, c))
        ys = (top_idx // w).float() / max(h - 1, 1) * 2.0 - 1.0
        xs = (top_idx % w).float() / max(w - 1, 1) * 2.0 - 1.0
        coords = torch.stack([xs, ys, torch.sin(math.pi * xs), torch.cos(math.pi * ys)], dim=-1)
        pe = self.coord_mlp(coords).to(gathered.dtype)
        return (gathered + pe + type_emb) * top_vals.unsqueeze(-1).clamp(0.1, 1.0).to(gathered.dtype)

    def forward(
        self,
        proj_s16: torch.Tensor,
        peel_prob: torch.Tensor,
        current_prob: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> torch.Tensor:
        bsz, c, h16, w16 = proj_s16.shape
        peel_16 = F.interpolate(peel_prob.float(), size=(h16, w16), mode='area')
        cur_16 = F.interpolate(current_prob.float(), size=(h16, w16), mode='area')
        pos_score = (cur_16 * (0.4 + 0.6 * peel_16)).squeeze(1)
        miss_score = ((1.0 - cur_16) * peel_16).squeeze(1)

        t_pos = self._extract_topk_tokens(pos_score, proj_s16, self.k_pos, self.pos_type)
        t_miss = self._extract_topk_tokens(miss_score, proj_s16, self.k_miss, self.miss_type)
        q_glob = self.global_queries.expand(bsz, -1, -1).to(proj_s16.dtype)
        tokens = torch.cat([q_glob, t_pos, t_miss], dim=1)
        img_tokens = proj_s16.flatten(2).transpose(1, 2)

        for blk in self.blocks:
            tokens, img_tokens = blk(tokens, img_tokens)

        q_out = self.mask_proj(tokens[:, :4, :])  # [B, 4, C]
        img_out = img_tokens.transpose(1, 2).reshape(bsz, c, h16, w16)
        resp = torch.einsum('bqc,bchw->bqhw', q_out.float(), img_out.float()) / math.sqrt(float(c))
        resp = self.out_norm(resp)
        return F.interpolate(resp, size=out_hw, mode='bilinear', align_corners=False).to(proj_s16.dtype)


# =============================================================================
# M1 (P5+): 整图级 + 实例级双层 2D FFT 刚性配准模块 (GlobalFFTShiftAligner)
# =============================================================================

class GlobalFFTShiftAligner(nn.Module):
    """整图级 2D FFT 互功率谱相位相关刚性配准（+0.02M 参数，~0.4ms，专治系统性公共平移 common_shift）。

    在 s4 分辨率上计算整图先验掩膜与两层剥离屋顶概率的 Hann 窗 2D FFT 相位相关，
    直接锁定 ±24px 范围内的全图刚性平移 (dx_g, dy_g)，并由极轻门控决定是否触发全图预对齐（干净图门控归零）。
    """

    def __init__(self, max_shift_px: float = 24.0, temp: float = 30.0):
        super().__init__()
        self.max_shift_px = float(max_shift_px)
        self.temp = float(temp)
        # 仅 6 维标量特征：[dx_norm, dy_norm, peak_conf, mean_abs_diff, shift_mag, fg_frac] -> 门控 + 残差微调
        self.gate_mlp = nn.Sequential(
            nn.Linear(6, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, 3),  # [dx_res_px, dy_res_px, global_gate_logit]
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        with torch.no_grad():
            self.gate_mlp[-1].bias.copy_(torch.tensor([0.0, 0.0, -2.5]))

    def forward(
        self,
        current_prob: torch.Tensor,
        w2_s4: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, _, out_h, out_w = current_prob.shape
        device = current_prob.device
        with torch.amp.autocast('cuda', enabled=False):
            cur_s4 = F.avg_pool2d(current_prob.float(), 4, 4)
            peel_s4 = w2_s4.float()
            sh, sw = cur_s4.shape[-2:]
            if peel_s4.shape[-2:] != (sh, sw):
                peel_s4 = F.interpolate(peel_s4, size=(sh, sw), mode='bilinear', align_corners=False)

            hy = torch.hann_window(sh, periodic=False, device=device, dtype=torch.float32)
            hx = torch.hann_window(sw, periodic=False, device=device, dtype=torch.float32)
            hann = torch.outer(hy, hx).view(1, 1, sh, sw)

            a_w = (cur_s4 - cur_s4.mean(dim=(-2, -1), keepdim=True)) * hann
            b_w = (peel_s4 - peel_s4.mean(dim=(-2, -1), keepdim=True)) * hann
            cross = torch.fft.rfft2(b_w) * torch.conj(torch.fft.rfft2(a_w))
            norm = torch.sqrt(cross.real ** 2 + cross.imag ** 2 + 1e-6)
            corr = torch.fft.fftshift(torch.fft.irfft2(cross / norm, s=(sh, sw)), dim=(-2, -1))

            # 构造中心像素偏移网格（单位：原图像素 = s4 格 * 4）
            ys_px = (torch.arange(sh, device=device, dtype=torch.float32) - sh // 2) * 4.0
            xs_px = (torch.arange(sw, device=device, dtype=torch.float32) - sw // 2) * 4.0
            gy, gx = torch.meshgrid(ys_px, xs_px, indexing='ij')
            valid_r = ((gx ** 2 + gy ** 2).sqrt() <= self.max_shift_px).float().view(1, 1, sh, sw)
            masked = corr * valid_r - (1.0 - valid_r) * 10.0
            prob = F.softmax(masked.flatten(2) * self.temp, dim=-1).view_as(corr)

            dx_fft = (prob * gx.view(1, 1, sh, sw)).sum(dim=(-2, -1))  # [B, 1]
            dy_fft = (prob * gy.view(1, 1, sh, sw)).sum(dim=(-2, -1))  # [B, 1]
            peak_conf = prob.flatten(2).amax(dim=-1)  # [B, 1]
            mean_diff = (cur_s4 - peel_s4).abs().mean(dim=(-2, -1))
            fg_frac = cur_s4.mean(dim=(-2, -1))
            has_fg = (fg_frac > 0.005).float()
            dx_fft = dx_fft * has_fg
            dy_fft = dy_fft * has_fg
            shift_mag = torch.sqrt(dx_fft ** 2 + dy_fft ** 2 + 1e-6) / self.max_shift_px

            feats = torch.cat([dx_fft / self.max_shift_px, dy_fft / self.max_shift_px, peak_conf, mean_diff, shift_mag, fg_frac], dim=1)
            meta = self.gate_mlp(feats)
            dx_px = (dx_fft + 4.0 * torch.tanh(meta[:, 0:1])).clamp(-self.max_shift_px, self.max_shift_px)
            dy_px = (dy_fft + 4.0 * torch.tanh(meta[:, 1:2])).clamp(-self.max_shift_px, self.max_shift_px)
            g_gate = torch.sigmoid(meta[:, 2:3]) * has_fg  # [B, 1]

            # 对整图先验做可微刚性平移（仅在 g_gate > 0 时平滑混合）
            ys = torch.linspace(-1.0, 1.0, out_h, device=device, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, out_w, device=device, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
            gx_s = grid_x.unsqueeze(0) - dx_px.view(bsz, 1, 1) * (2.0 / max(out_w - 1, 1))
            gy_s = grid_y.unsqueeze(0) - dy_px.view(bsz, 1, 1) * (2.0 / max(out_h - 1, 1))
            warped = F.grid_sample(current_prob.float(), torch.stack([gx_s, gy_s], dim=-1), mode='bilinear', padding_mode='zeros', align_corners=True)
            g_4d = g_gate.view(bsz, 1, 1, 1)
            aligned_prob = (current_prob.float() + g_4d * (warped - current_prob.float())).clamp(0.0, 1.0)
            return {
                'aligned_prob': aligned_prob.to(current_prob.dtype),
                'dx_px': dx_px,
                'dy_px': dy_px,
                'g_gate': g_gate,
            }


def global_fft_shift_loss(
    gs_out: dict[str, torch.Tensor],
    shift_target_s4: torch.Tensor,
    shift_active_s4: torch.Tensor,
    shift_weight_s4: torch.Tensor,
) -> torch.Tensor:
    """用公开合成错标的逐实例偏移真值自动识别全图公共平移，直接监督全局 FFT 门控与位移。"""
    with torch.amp.autocast('cuda', enabled=False):
        st = shift_target_s4.float()
        sa = shift_active_s4.float()
        sw = shift_weight_s4.float()
        bsz = st.shape[0]
        tgt_dx = st.new_zeros((bsz, 1))
        tgt_dy = st.new_zeros((bsz, 1))
        tgt_gate = st.new_zeros((bsz, 1))
        for b in range(bsz):
            m = sa[b, 0] > 0.5
            fg = sw[b, 0] > 0.1
            if m.sum() < 8 or fg.sum() < 8:
                continue
            dx_vals = st[b, 0, m]
            dy_vals = st[b, 1, m]
            # 若大部分偏移建筑方向高度一致（标准差 < 2px）且占比 >= 20%，视为系统性公共平移
            std_xy = float((dx_vals.std() + dy_vals.std()).item()) if dx_vals.numel() > 1 else 0.0
            frac = float(m.sum().item()) / float(fg.sum().item())
            if std_xy < 2.0 and frac >= 0.20:
                tgt_dx[b, 0] = dx_vals.mean()
                tgt_dy[b, 0] = dy_vals.mean()
                tgt_gate[b, 0] = 1.0
        l_gate = F.binary_cross_entropy(gs_out['g_gate'].float().clamp(1e-5, 1.0 - 1e-5), tgt_gate)
        has_g = tgt_gate > 0.5
        if has_g.any():
            l_xy = F.smooth_l1_loss(gs_out['dx_px'][has_g] / 16.0, tgt_dx[has_g] / 16.0, beta=0.15) + F.smooth_l1_loss(
                gs_out['dy_px'][has_g] / 16.0, tgt_dy[has_g] / 16.0, beta=0.15
            )
            return l_gate + l_xy
        return l_gate


# =============================================================================
# M4 (P6+): 无参考成像风格 FiLM 路由 (StyleAdaptiveFiLM，+0.02M 参数，消除三库域冲突)
# =============================================================================

class StyleAdaptiveFiLM(nn.Module):
    """从全图 s32 特征自动提取成像倾角/密度风格向量，对 s4 与 dec_full 做零初始化 FiLM 仿射调制（零数据集标签泄漏）。"""

    def __init__(self, in_dim: int = 64, s4_dim: int = 64, dec_dim: int = 16):
        super().__init__()
        self.s4_dim = int(s4_dim)
        self.dec_dim = int(dec_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 2, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, (s4_dim + dec_dim) * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, proj_s32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_f = proj_s32.float().mean(dim=(2, 3))
        std_f = proj_s32.float().var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
        out = self.mlp(torch.cat([mean_f, std_f], dim=1))
        g_s4, b_s4, g_dec, b_dec = torch.split(out, [self.s4_dim, self.s4_dim, self.dec_dim, self.dec_dim], dim=1)
        g_s4 = (0.5 * torch.tanh(g_s4)).unsqueeze(-1).unsqueeze(-1)
        b_s4 = (0.5 * torch.tanh(b_s4)).unsqueeze(-1).unsqueeze(-1)
        g_dec = (0.5 * torch.tanh(g_dec)).unsqueeze(-1).unsqueeze(-1)
        b_dec = (0.5 * torch.tanh(b_dec)).unsqueeze(-1).unsqueeze(-1)
        return g_s4, b_s4, g_dec, b_dec


# =============================================================================
# M2 (P6+): 实例级完好建筑零误伤门控 (InstanceCleanLockGate，消灭错标图 836 万像素误伤)
# =============================================================================

class InstanceCleanLockGate(nn.Module):
    """对图内每栋已有屋顶独立预测“出错概率 e_i ∈ (0,1)”，完好建筑整栋锁死不被全图修补头乱咬。"""

    def __init__(self, dec_s4_ch: int = 32, max_instances: int = 48):
        super().__init__()
        self.max_instances = int(max_instances)
        # 每栋在 s4 外扩 2 格池化：[dec_s4(32), cur_s4(1), w2_s4(1), abs_diff(1), proto_pos(1)] -> 36ch
        self.inst_enc = nn.Sequential(
            nn.Conv2d(dec_s4_ch + 4, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 1),
        )
        nn.init.normal_(self.inst_enc[-1].weight, std=0.02)
        nn.init.constant_(self.inst_enc[-1].bias, 0.5)

    def forward(
        self,
        dec_s4: torch.Tensor,
        current_prob: torch.Tensor,
        w2_s4: torch.Tensor,
        proto_maps_s4: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> dict:
        bsz, _, s4_h, s4_w = dec_s4.shape
        device = dec_s4.device
        cur_s4 = F.avg_pool2d(current_prob.float(), 4, 4)
        w2_f = w2_s4.float()
        if w2_f.shape[-2:] != (s4_h, s4_w):
            w2_f = F.interpolate(w2_f, size=(s4_h, s4_w), mode='bilinear', align_corners=False)
        diff_s4 = (cur_s4 - w2_f).abs()
        proto_p = proto_maps_s4[:, 0:1].float()
        if proto_p.shape[-2:] != (s4_h, s4_w):
            proto_p = F.interpolate(proto_p, size=(s4_h, s4_w), mode='bilinear', align_corners=False)
        feat_s4 = torch.cat([dec_s4.float(), cur_s4, w2_f, diff_s4, proto_p], dim=1).to(dec_s4.dtype)

        cur_np = (cur_s4[:, 0].detach().cpu().numpy() >= 0.35)
        lock_maps = []
        inst_preds = []

        for b in range(bsz):
            labels_s4, inst_list = _extract_instances_s4(cur_np[b], max_instances=self.max_instances)
            if not inst_list:
                # 纯空白区允许新建（lock=1.0）
                lock_maps.append(torch.ones((s4_h, s4_w), device=device, dtype=torch.float32))
                continue
            boxes_norm = []
            boxes_s4 = []
            iids = []
            for iid, sx0, sy0, sx1, sy1 in inst_list:
                x0 = max(0, sx0 - 3)
                y0 = max(0, sy0 - 3)
                x1 = min(s4_w - 1, sx1 + 3)
                y1 = min(s4_h - 1, sy1 + 3)
                boxes_s4.append((x0, y0, x1, y1))
                iids.append(iid)
                boxes_norm.append([
                    (x0 / max(s4_w - 1, 1)) * 2.0 - 1.0,
                    (y0 / max(s4_h - 1, 1)) * 2.0 - 1.0,
                    (x1 / max(s4_w - 1, 1)) * 2.0 - 1.0,
                    (y1 / max(s4_h - 1, 1)) * 2.0 - 1.0,
                ])
            bn_t = torch.tensor(boxes_norm, device=device, dtype=torch.float32)
            rois = _roi_align_pure_torch(feat_s4[b : b + 1], bn_t, out_size=7)
            logits = self.inst_enc(rois.to(dec_s4.dtype)).float()[:, 0]  # [N]
            probs = torch.sigmoid(logits)

            # 将每栋的出错概率映射到自身 s4 膨胀域；空白区保持 1.0 不阻挡漏标找回
            num_l = int(labels_s4.max()) + 1
            lut = torch.ones((num_l,), device=device, dtype=torch.float32)
            ids_t = torch.tensor(iids, device=device, dtype=torch.long)
            lut[ids_t] = probs
            lab_t = torch.from_numpy(labels_s4).to(device=device, dtype=torch.long).clamp(0, num_l - 1)
            # 对已有建筑外扩 1 格 s4 (4px) 保护其完整边界不被乱咬
            fg_lock = lut[lab_t]
            lock_maps.append(fg_lock)
            if self.training:
                inst_preds.append({'batch_idx': b, 'logits': logits, 'boxes_s4': boxes_s4})

        lock_s4 = torch.stack(lock_maps, dim=0).unsqueeze(1)
        lock_full = F.interpolate(lock_s4, size=out_hw, mode='bilinear', align_corners=False)
        return {'lock_full': lock_full, 'inst_preds': inst_preds}


def instance_clean_lock_loss(
    inst_lock_out: dict,
    current: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """直接监督每栋已有屋顶的“有错(1) vs 完好(0)”二分类门控，专门消灭错标图里完好建筑的误伤！"""
    preds = inst_lock_out.get('inst_preds') or []
    if not preds:
        return current.sum() * 0.0
    cur_s4 = (F.avg_pool2d(current.float(), 4, 4)[:, 0] >= 0.45)
    ref_s4 = (F.avg_pool2d(reference.float(), 4, 4)[:, 0] >= 0.45)
    val_s4 = (F.avg_pool2d(valid.float(), 4, 4)[:, 0] > 0.5)
    total = current.new_zeros((), dtype=torch.float32)
    cnt = 0
    for rec in preds:
        b = int(rec['batch_idx'])
        logits = rec['logits']
        targets = []
        for x0, y0, x1, y1 in rec['boxes_s4']:
            c_sub = cur_s4[b, y0 : y1 + 1, x0 : x1 + 1]
            r_sub = ref_s4[b, y0 : y1 + 1, x0 : x1 + 1]
            v_sub = val_s4[b, y0 : y1 + 1, x0 : x1 + 1]
            inter = (c_sub & r_sub & v_sub).sum().float()
            union = ((c_sub | r_sub) & v_sub).sum().float()
            iou = float((inter / union.clamp_min(1.0)).item()) if union.item() > 0 else 1.0
            targets.append(1.0 if iou < 0.94 else 0.0)
        t_t = torch.tensor(targets, device=logits.device, dtype=torch.float32)
        # 对完好建筑 (t=0) 施加 1.4x 权重，严防误伤完好建筑
        w = 1.0 + 0.4 * (1.0 - t_t)
        loss_b = (F.binary_cross_entropy_with_logits(logits.float(), t_t, reduction='none') * w).sum() / w.sum().clamp_min(1.0)
        total = total + loss_b
        cnt += 1
    return total / float(max(cnt, 1))


class PureLiteV2Corrector(GLLightMambaCorrector):
    """PureLite-V2 严格轻量化（Lite-VMamba-T, 15.7M–16.3M）纯无蒸馏屋顶纠错网络（P1–P7 统一实现）。"""

    def __init__(
        self,
        use_peeler: bool = True,
        use_pure_prompt: bool = True,
        use_phys3d_aux: bool = True,
        use_blank_recovery: bool = False,
        use_sparse_box_sdf: bool = False,
        use_dual_fft_shift: bool = False,
        use_style_film: bool = False,
        use_action_obj_gate: bool = False,
        use_hetero_r2: bool = False,
        sparse_disagree_thresh: float = 0.08,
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
        self.use_pure_prompt = bool(use_pure_prompt)
        self.use_phys3d_aux = bool(use_phys3d_aux)
        self.use_blank_recovery = bool(use_blank_recovery)
        self.use_sparse_box_sdf = bool(use_sparse_box_sdf)
        self.use_dual_fft_shift = bool(use_dual_fft_shift)
        self.use_style_film = bool(use_style_film)
        self.use_action_obj_gate = bool(use_action_obj_gate)
        self.use_hetero_r2 = bool(use_hetero_r2)
        self.sparse_disagree_thresh = float(sparse_disagree_thresh)
        self.max_train_rois = int(max_train_rois)
        self.max_eval_rois = int(max_eval_rois)
        self.max_blank_objs = int(max_blank_objs)

        # P1: 两层软背景剥离 + 纯轻量双向 Prompt 交叉注意力 + 公开 3D 几何辅助头（仅训练用）
        self.peeler = TwoLayerSoftBackgroundPeeler(neck_dim=self.neck_dim, local_s2_ch=32) if self.use_peeler else None
        self.prompt_decoder = PureTwoWayPromptDecoder(dim=self.neck_dim) if self.use_pure_prompt else None
        if self.use_phys3d_aux:
            self.phys_offset_head = nn.Sequential(DSConvBlock(self.neck_dim, 32), nn.Conv2d(32, 2, 1))
            self.phys_facade_head = nn.Sequential(DSConvBlock(self.neck_dim, 32), nn.Conv2d(32, 1, 1))
        else:
            self.phys_offset_head = None
            self.phys_facade_head = None

        # P2: 全图整栋自监督找回 + O3 范例对象级门控
        self.blank_recovery = BlankRoofRecoveryHead(neck_dim=self.neck_dim, proto_ch=3) if self.use_blank_recovery else None

        # P3: 稀疏触发对象级 2.5x 外扩框 2D FFT 相位相关（邻居消歧）-> 1.25x 紧致框截断 SDF
        if self.use_sparse_box_sdf:
            self.box25_aligner = Box25xPhaseCorrAligner(neck_dim=self.neck_dim, local_s2_ch=32)
            self.tight_sdf_head = TightBoxTruncatedSDFHead(roi_size=64, trunc_px=16.0, sharp_beta=10.0)
            self.inst_canvas_fuse = nn.Sequential(
                nn.Conv2d(6, 16, 3, padding=1, bias=False),
                _gn(16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 2, 1),
            )
            nn.init.normal_(self.inst_canvas_fuse[-1].weight, std=0.02)
            with torch.no_grad():
                self.inst_canvas_fuse[-1].bias.copy_(torch.tensor([0.0, -1.0]))
        else:
            self.box25_aligner = None
            self.tight_sdf_head = None
            self.inst_canvas_fuse = None

        # P5+: 整图 + 实例双层 2D FFT 刚性配准 (M1)
        self.global_fft_shift = GlobalFFTShiftAligner(max_shift_px=24.0) if self.use_dual_fft_shift else None

        # P6+: 无参考成像风格 FiLM 路由 (M4) + 实例级完好建筑零误伤门控 (M2)
        self.style_film = StyleAdaptiveFiLM(in_dim=self.neck_dim, s4_dim=self.neck_dim, dec_dim=16) if self.use_style_film else None
        self.inst_clean_lock = InstanceCleanLockGate(dec_s4_ch=32) if self.use_action_obj_gate else None

        # P7: 异构 Stage-2 独立残余精修头 (M5，仅 Round >= 2 激活，专攻 1-5px 微移/缺角/毛刺)
        if self.use_hetero_r2:
            self.r2_refine_head = nn.Sequential(
                nn.Conv2d(16 + 4, 16, 3, padding=1, bias=False),
                _gn(16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
                _gn(16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 2, 1),  # [r2_delta_raw, r2_gate_logit]
            )
            nn.init.normal_(self.r2_refine_head[-1].weight, std=0.02)
            with torch.no_grad():
                self.r2_refine_head[-1].bias.copy_(torch.tensor([0.0, -2.0]))
        else:
            self.r2_refine_head = None

        extra_new = (
            (2 if self.use_peeler else 0)
            + (4 if self.use_pure_prompt else 0)
            + (1 if self.use_blank_recovery else 0)
            + (3 if self.use_sparse_box_sdf else 0)
            + (1 if self.use_dual_fft_shift else 0)
            + (1 if self.use_action_obj_gate else 0)
        )
        if extra_new > 0:
            old_prop_in = self.proposal_head[0].in_channels
            self.proposal_head[0] = nn.Conv2d(old_prop_in + extra_new, 16, 1, bias=False)
            old_acc_in = self.accept_head.classifier[0].in_channels
            self.accept_head.classifier[0] = nn.Conv2d(old_acc_in + extra_new, 24, 1, bias=False)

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
            if self.o3_matcher is not None:
                cache['proto_emb_s4'] = self.o3_matcher.encode_embed(proj_feats[0])
        else:
            cache['peel_out'] = None

        if self.box25_aligner is not None:
            cache['roi_s4_c'] = self.box25_aligner.s4_compress(proj_feats[0])
            cache['roi_s8_c'] = self.box25_aligner.s8_compress(proj_feats[1])
            cache['roi_s2_c'] = self.box25_aligner.s2_compress(cache['l_rgb_s2'])

        if self.phys_offset_head is not None and self.training:
            cache['phys_offset_s4'] = self.phys_offset_head(proj_feats[0])
            cache['phys_facade_s4'] = self.phys_facade_head(proj_feats[0])
        if self.style_film is not None:
            g_s4, b_s4, g_dec, b_dec = self.style_film(proj_feats[3])
            proj_feats[0] = proj_feats[0] * (1.0 + g_s4.to(proj_feats[0].dtype)) + b_s4.to(proj_feats[0].dtype)
            cache['proj_feats'] = proj_feats
            cache['style_dec_gb'] = (g_dec, b_dec)
        return cache

    def _run_sparse_box_sdf(
        self,
        cache: dict,
        current_probability: torch.Tensor,
        peel_prob_full: torch.Tensor,
        blank_objs_batch: list[list[dict]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        bsz, _, out_h, out_w = current_probability.shape
        device = current_probability.device
        add_per_b: list[torch.Tensor] = []
        erase_per_b: list[torch.Tensor] = []
        cov_per_b: list[torch.Tensor] = []
        roi_records: list[dict] = []

        max_rois = self.max_train_rois if self.training else self.max_eval_rois
        cur_s4_t = F.avg_pool2d(current_probability.detach().float(), 4, 4)[:, 0]
        peel_s4_t = F.avg_pool2d(peel_prob_full.detach().float(), 4, 4)[:, 0]
        cur_s4_np = (cur_s4_t.cpu().numpy() >= 0.35)
        disagree_s4_np = (cur_s4_t - peel_s4_t).abs().cpu().numpy()
        s_coarse = self.box25_aligner.roi_size

        for b in range(bsz):
            add_b = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)
            erase_b = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)
            cov_b = torch.zeros((out_h, out_w), device=device, dtype=torch.float32)

            labels_s4, inst_list = _extract_instances_s4(cur_s4_np[b], max_instances=max_rois * 2)
            blank_objs = blank_objs_batch[b][: self.max_blank_objs] if b < len(blank_objs_batch) else []

            # 推理期稀疏触发：跳过与剥离屋顶高度一致的干净建筑（保速度 + 严守 clean >= 98.5%）
            if not self.training and inst_list:
                scored = []
                for tup in inst_list:
                    iid, sx0, sy0, sx1, sy1 = tup
                    y0 = max(0, sy0 - 2)
                    y1 = min(labels_s4.shape[0], sy1 + 2)
                    x0 = max(0, sx0 - 2)
                    x1 = min(labels_s4.shape[1], sx1 + 2)
                    dis = float(disagree_s4_np[b, y0:y1, x0:x1].mean()) if (y1 > y0 and x1 > x0) else 0.0
                    if dis >= self.sparse_disagree_thresh:
                        scored.append((dis, tup))
                scored.sort(key=lambda t: t[0], reverse=True)
                inst_list = [tup for _, tup in scored[:max_rois]]
            else:
                inst_list = inst_list[:max_rois]

            if not inst_list and not blank_objs:
                add_per_b.append(add_b)
                erase_per_b.append(erase_b)
                cov_per_b.append(cov_b)
                continue

            boxes_25x_list: list[list[float]] = []
            orig_boxes_list: list[list[float]] = []
            target_rois_list: list[torch.Tensor] = []
            is_blank_flags: list[bool] = []
            labels_s4_t = torch.from_numpy(labels_s4).to(device=device)

            for iid, sx0, sy0, sx1, sy1 in inst_list:
                px0, py0, px1, py1 = sx0 * 4.0, sy0 * 4.0, sx1 * 4.0, sy1 * 4.0
                b25 = _expand_square_box(px0, py0, px1, py1, self.box25_aligner.expand_scale, self.box25_aligner.min_box_side, out_h, out_w)
                boxes_25x_list.append(b25)
                orig_boxes_list.append([px0, py0, px1, py1])
                is_blank_flags.append(False)
                t_s4 = (labels_s4_t == iid).float().view(1, 1, labels_s4.shape[0], labels_s4.shape[1])
                b_norm = _boxes_px_to_norm(torch.tensor([b25], device=device, dtype=torch.float32), out_h, out_w)
                target_rois_list.append(_roi_align_pure_torch(t_s4, b_norm, out_size=s_coarse))

            for obj in blank_objs:
                px0, py0, px1, py1 = obj['box_px']
                b25 = _expand_square_box(px0, py0, px1, py1, 2.2, self.box25_aligner.min_box_side, out_h, out_w)
                boxes_25x_list.append(b25)
                orig_boxes_list.append([px0, py0, px1, py1])
                is_blank_flags.append(True)
                target_rois_list.append(torch.zeros((1, 1, s_coarse, s_coarse), device=device, dtype=torch.float32))

            boxes_25x_t = torch.tensor(boxes_25x_list, device=device, dtype=torch.float32)
            target_rois_t = torch.cat(target_rois_list, dim=0)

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

                if not is_blank_flags[i]:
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

        return (
            torch.stack(add_per_b, dim=0).unsqueeze(1),
            torch.stack(erase_per_b, dim=0).unsqueeze(1),
            torch.stack(cov_per_b, dim=0).unsqueeze(1),
            roi_records,
        )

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

        peel_out = cache.get('peel_out')
        w2_full = cache['w2_full'] if peel_out is not None else rgb_prob.float()
        w2_s4 = peel_out['w2_s4'] if peel_out is not None else F.avg_pool2d(rgb_prob, 4, 4)

        # M1 (P5+): 整图级 2D FFT 刚性预配准（检测全图系统性公共平移，先复位再进后续模块）
        global_shift_out = None
        working_prob = current_probability
        if self.global_fft_shift is not None:
            global_shift_out = self.global_fft_shift(current_probability, w2_s4)
            working_prob = global_shift_out['aligned_prob']

        prior_in = torch.cat([working_prob, last_change], dim=1)
        prior_s2, prior_s4_to_s32 = self.prior_encoder(prior_in)
        local_s2, enhanced_s4, _ = self.local_branch.forward_step(
            l_rgb_s2=cache['l_rgb_s2'],
            l_rgb_s4=cache['l_rgb_s4'],
            prior_s2=prior_s2,
            prior_s4=prior_s4_to_s32[0],
            global_s4=proj_feats[0],
            rgb_prob=rgb_prob,
            current_prob=working_prob,
        )
        proj_feats[0] = enhanced_s4

        dec_s4, dec_full = self.neck_decoder.decode(
            proj_feats=proj_feats,
            enh_cached=enh_cached,
            prior_feats_s4_to_s32=prior_s4_to_s32,
            out_hw=out_hw,
            local_s2=local_s2,
            raw_rgb_full=cache.get('norm_rgb'),
            current_full=working_prob,
        )
        if 'style_dec_gb' in cache:
            g_dec, b_dec = cache['style_dec_gb']
            dec_full = dec_full * (1.0 + g_dec.to(dec_full.dtype)) + b_dec.to(dec_full.dtype)

        proto_maps_full = self.o3_matcher(cache['proto_emb_s4'], rgb_prob, working_prob, out_hw)
        proto_maps_s4 = F.avg_pool2d(proto_maps_full.float(), 4, 4)

        # P1: 纯轻量双向 Prompt 交叉注意力（无外部教师）
        prompt_maps = None
        if self.prompt_decoder is not None:
            prompt_maps = self.prompt_decoder(proj_feats[2], w2_full, working_prob, out_hw)

        # P2: 全图空白区整栋找回（对象级 O3 门控）
        blank_out = None
        blank_objs_batch: list[list[dict]] = [[] for _ in range(current_probability.shape[0])]
        blank_boost_full = None
        if self.blank_recovery is not None:
            blank_out = self.blank_recovery(proj_feats[0], w2_s4, working_prob, proto_maps_s4)
            blank_objs_batch = self.blank_recovery.propose_blank_objects(
                blank_out, w2_s4, proto_maps_s4, out_hw, max_objects=self.max_blank_objs
            )
            blank_boost_full = self.blank_recovery.build_object_gated_blank_boost(blank_out, blank_objs_batch, out_hw)

        # M2 (P6+): 实例级完好建筑零误伤门控（完好建筑整栋锁死不被全图修补头误咬）
        inst_lock_out = None
        inst_lock_full = None
        if self.inst_clean_lock is not None:
            inst_lock_out = self.inst_clean_lock(dec_s4, working_prob, w2_s4, proto_maps_s4, out_hw)
            inst_lock_full = inst_lock_out['lock_full']

        # P3: 稀疏对象级 2.5x 相位相关 -> 1.25x 紧致框截断 SDF
        inst_add = inst_erase = inst_cov = None
        roi_records: list[dict] = []
        if self.use_sparse_box_sdf:
            inst_add, inst_erase, inst_cov, roi_records = self._run_sparse_box_sdf(
                cache=cache,
                current_probability=working_prob,
                peel_prob_full=w2_full.to(current_probability.dtype),
                blank_objs_batch=blank_objs_batch,
            )

        extras: list[torch.Tensor] = [proto_maps_full]
        if self.use_peeler:
            extras.append(cache['w1_full'].to(current_probability.dtype))
            extras.append(cache['w2_full'].to(current_probability.dtype))
        if prompt_maps is not None:
            extras.append(prompt_maps.to(current_probability.dtype))
        if blank_boost_full is not None:
            extras.append(blank_boost_full.to(current_probability.dtype))
        if inst_add is not None:
            extras.append(inst_add.to(current_probability.dtype))
            extras.append(inst_erase.to(current_probability.dtype))
            extras.append(inst_cov.to(current_probability.dtype))
        if global_shift_out is not None:
            extras.append(working_prob.to(current_probability.dtype))
        if inst_lock_full is not None:
            extras.append(inst_lock_full.to(current_probability.dtype))

        extra_full = torch.cat(extras, dim=1)
        prop_in = torch.cat([dec_full, rgb_prob, current_probability, extra_full], dim=1)

        prop_out = self.proposal_head(prop_in)
        delta_raw = torch.tanh(prop_out[:, :1])
        gate = torch.sigmoid(prop_out[:, 1:2])
        if inst_lock_full is not None:
            # 动作解耦门控：已有建筑内乘以实例级出错概率（完好建筑锁死），空白区 lock=1 畅通新建
            gate = gate * inst_lock_full.to(gate.dtype)

        base_logit = prob_to_logit(working_prob, eps=0.02)
        refine_logit = base_logit + (gate.float() * self.logit_scale * delta_raw.float())

        if blank_boost_full is not None and not self.use_sparse_box_sdf:
            blank_factor = (1.0 - working_prob.float()).clamp(0.0, 1.0)
            refine_logit = refine_logit + 5.0 * blank_factor * blank_boost_full.float()

        if self.inst_canvas_fuse is not None and inst_add is not None:
            base_prob_tmp = torch.sigmoid(refine_logit)
            fuse_in = torch.cat(
                [base_prob_tmp, inst_add, inst_erase, inst_cov, w2_full.float(), working_prob.float()], dim=1
            ).to(current_probability.dtype)
            fuse_out = self.inst_canvas_fuse(fuse_in).float()
            inst_delta = torch.tanh(fuse_out[:, :1]) * 6.0
            inst_blend = torch.sigmoid(fuse_out[:, 1:2])
            geom_push = 3.5 * (inst_add - inst_erase)
            cand_logit = refine_logit + inst_cov * (inst_blend * inst_delta + 0.5 * geom_push)
        else:
            cand_logit = refine_logit

        # M5 (P7): 异构 Stage-2 残余精修头（仅在第 2 轮有历史修改时激活，专攻 1-5px 微移/小缺角/边界抛光）
        if self.r2_refine_head is not None:
            is_r2 = (last_change.abs().amax(dim=(1, 2, 3), keepdim=True) >= 1e-5).float()
            r2_in = torch.cat([dec_full, rgb_prob, current_probability, last_change, w2_full.to(dec_full.dtype)], dim=1)
            r2_out = self.r2_refine_head(r2_in).float()
            r2_delta = torch.tanh(r2_out[:, :1]) * 4.0
            r2_gate = torch.sigmoid(r2_out[:, 1:2])
            if inst_lock_full is not None:
                r2_gate = r2_gate * inst_lock_full.float()
            cand_logit = cand_logit + is_r2 * (r2_gate * r2_delta)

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
        if global_shift_out is not None:
            out['global_shift_out'] = global_shift_out
        if inst_lock_out is not None:
            out['inst_lock_out'] = inst_lock_out
        return out
