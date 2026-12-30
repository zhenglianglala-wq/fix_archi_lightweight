"""GL-LightMamba 统一轻量化双骨干屋顶标注纠错模型（支持 V1–V6 严格单模块逐级消融）。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .lite_vmamba import FullVMambaTEncoder, LiteVMambaTEncoder
from .modules import (
    DSConvBlock,
    LiteMultiScaleAcceptHead,
    LitePriorPyramid,
    LiteShiftWarpHead,
    LocalShiftBranch,
    PurifiedMultiPrototypeMatcher,
    SemanticCenterAndFeatureGradHead,
    UnifiedLiteNeckDecoder,
    _gn,
    compute_prior_distance_field,
    prob_to_logit,
)


class GLLightMambaCorrector(nn.Module):
    """全局—局部非对称双骨干轻量化屋顶标注纠错网络。

    严格单模块消融档位：
    - V1: backbone_mode='full' + 统一 D=64 轻量非主干/接受头（纯非主干轻量化）
    - V2: backbone_mode='lite'（+ Lite-VMamba-T 骨干本体架构轻量化，预训练切片热启动）
    - V3: V2 + use_local_branch=True（+ 骨干二 LocalShiftBranch，补 stride 2 细节与局部偏移相关匹配）
    - V4: V3 + use_o1_birth=True（+ O1 开放版距离场解耦新建通路）
    - V5: V4 + use_o2_center_fg=True（+ O2-FG 实例屋顶中心峰 + 零参数 stride 4 语义特征变化域）
    - V6: V5 + use_o3_prototype=True（+ O3 噪声净化轻量多原型图内上下文匹配）
    """

    def __init__(
        self,
        backbone_mode: str = 'lite',
        lite_depths: tuple[int, int, int, int] = (2, 2, 4, 2),
        lite_mlp_ratio: float = 2.0,
        neck_dim: int = 64,
        pretrained_file: str | None = None,
        vendor_dir: str | None = None,
        use_local_branch: bool = False,
        use_o1_birth: bool = False,
        o1_version: str = 'v1',
        use_o2_center_fg: bool = False,
        use_o3_prototype: bool = False,
        use_shift_warp: bool = False,
        use_dysample_s1: bool = False,
        use_o4_geo_accept: bool = False,
        logit_scale: float = 8.0,
        detach_accept_inputs: bool = True,
    ):
        super().__init__()
        if backbone_mode not in ('full', 'lite'):
            raise ValueError('backbone_mode 必须为 full 或 lite')
        if o1_version not in ('v1', 'v2'):
            raise ValueError('o1_version 必须为 v1 或 v2')
        self.backbone_mode = backbone_mode
        self.neck_dim = int(neck_dim)
        self.use_local_branch = bool(use_local_branch)
        self.use_o1_birth = bool(use_o1_birth)
        self.o1_version = str(o1_version)
        self.use_o2_center_fg = bool(use_o2_center_fg)
        self.use_o3_prototype = bool(use_o3_prototype)
        self.use_shift_warp = bool(use_shift_warp)
        self.use_dysample_s1 = bool(use_dysample_s1)
        self.use_o4_geo_accept = bool(use_o4_geo_accept)
        self.logit_scale = float(logit_scale)
        self.detach_accept_inputs = bool(detach_accept_inputs)

        # 1. 骨干一：全局语义与整栋漏标主干（原版 VMamba-T 或源码级轻量化 Lite-VMamba-T）
        if backbone_mode == 'full':
            self.rgb_encoder = FullVMambaTEncoder(vendor_dir=vendor_dir, pretrained_file=pretrained_file)
            enc_channels = list(FullVMambaTEncoder.out_channels)
        else:
            self.rgb_encoder = LiteVMambaTEncoder(
                depths=lite_depths,
                mlp_ratio=lite_mlp_ratio,
                vendor_dir=vendor_dir,
                pretrained_file=pretrained_file,
            )
            enc_channels = list(LiteVMambaTEncoder.out_channels)
        self.enc_channels = enc_channels

        # 2. 轻量先验金字塔（V4+ 接收 [cur, last_change, D_prior] 3 通道；V1-V3 同样可兼容 2/3 通道，这里按 O1 严格切换）
        prior_in_ch = 3 if self.use_o1_birth else 2
        self.prior_encoder = LitePriorPyramid(in_channels=prior_in_ch, out_ch=16)

        # 3. 骨干二（可选，V3+）：极轻高分局部偏移与细节辅骨干（仅 stride 2/4）
        self.local_branch = (
            LocalShiftBranch(
                rgb_s2_in=enc_channels[1],
                global_dim=self.neck_dim,
                out_s2=32,
                out_s4=48,
            )
            if self.use_local_branch
            else None
        )

        # 3.5 可选轻量 2D 偏移场预对齐头（R3+，专攻 shift 刚性平移短板）
        self.shift_warp = (
            LiteShiftWarpHead(global_dim=self.neck_dim, prior_ch=16, corr_ch=16, max_shift_px=16.0)
            if self.use_shift_warp
            else None
        )

        # 4. 统一 D 维共享语义投影 + 缓存冲突门控融合 + 轻量 FPN 解码
        self.neck_decoder = UnifiedLiteNeckDecoder(
            stage_channels=(enc_channels[2], enc_channels[3], enc_channels[4], enc_channels[5]),
            dim=self.neck_dim,
            prior_ch=16,
            use_local_s2_skip=self.use_local_branch,
            local_s2_ch=32,
            use_dysample_s1=self.use_dysample_s1,
        )

        # 5. 可选 O2-FG（V5+）：实例屋顶中心峰（盆底）+ 零参数语义特征变化域（盆壁）
        self.o2_head = SemanticCenterAndFeatureGradHead(img_dim=self.neck_dim) if self.use_o2_center_fg else None

        # 6. 可选 O3（V6）：噪声净化轻量多原型图内上下文匹配
        self.o3_matcher = PurifiedMultiPrototypeMatcher(img_dim=self.neck_dim) if self.use_o3_prototype else None

        # 7. 极轻量全分辨率修边提议头（Refine）
        extra_prop_ch = (
            (1 if self.use_o1_birth else 0)
            + (2 if self.use_o2_center_fg else 0)
            + (3 if self.use_o3_prototype else 0)
            + (1 if self.use_shift_warp else 0)
        )
        prop_in_ch = 16 + 2 + extra_prop_ch  # dec_full(16) + rgb_prob(1) + cur(1) + extras
        self.proposal_head = nn.Sequential(
            nn.Conv2d(prop_in_ch, 16, 1, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            _gn(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 2, 1),  # [refine_delta_raw, refine_gate_logit]
        )
        nn.init.normal_(self.proposal_head[-1].weight, std=0.05)
        with torch.no_grad():
            self.proposal_head[-1].bias.copy_(torch.tensor([0.0, -1.5]))

        # 8. 可选 O1（V4+）：开放版解耦空白区新建头（Birth，脱离 -3.89 负偏置与双层 gate 乘法）
        if self.use_o1_birth:
            self.birth_head = nn.Sequential(
                nn.Conv2d(prop_in_ch, 16, 1, bias=False),
                _gn(16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
                _gn(16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 1, 1),
            )
            nn.init.normal_(self.birth_head[-1].weight, std=0.05)
            with torch.no_grad():
                # v2 采用 -3.0 安全偏置 + 0.0 初始 RGB 权重，避免 r1 在干净图上硬灌纯影像假阳性
                self.birth_head[-1].bias.fill_(-3.0 if self.o1_version == 'v2' else -1.0)
            self.birth_rgb_alpha = nn.Parameter(torch.tensor(0.0 if self.o1_version == 'v2' else 0.5))
        else:
            self.birth_head = None
            self.birth_rgb_alpha = None

        # 9. 重构轻量化多尺度接受头（78.8G -> ~1.8 GMACs/轮，支持 O4-Lite 几何先验增强）
        extra_acc_ch = extra_prop_ch
        self.accept_head = LiteMultiScaleAcceptHead(
            img_dim=self.neck_dim,
            dec_s4_ch=32,
            extra_scalar_ch=extra_acc_ch,
            use_o4_geo_accept=self.use_o4_geo_accept,
        )

        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def freeze_for_accept_stage(self) -> None:
        """阶段 2 专用：冻结骨干与提议路径，仅训练轻量化多尺度接受头。"""
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith('accept_head.')

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def encode_rgb(self, rgb: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        """仅编码 RGB 影像（多轮闭环只执行 1 次并缓存所有与先验无关的静态特征）。"""
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('彩色影像应为 [B, 3, H, W]')
        out_hw = rgb.shape[-2:]
        norm_rgb = (rgb - self.rgb_mean) / self.rgb_std
        raw_feats = self.rgb_encoder(norm_rgb)  # [norm_rgb, s2, s4, s8, s16, s32]
        proj_feats, enh_cached, rgb_roof_logits = self.neck_decoder.encode_shared_pyramid(raw_feats[2:6], out_hw)

        l_rgb_s2 = l_rgb_s4 = None
        if self.local_branch is not None:
            l_rgb_s2, l_rgb_s4 = self.local_branch.encode_rgb_local(rgb, raw_feats[1])

        center_pred = fg_map = None
        if self.o2_head is not None:
            center_pred, fg_map = self.o2_head(proj_feats[0], out_hw)

        proto_emb_s4 = None
        if self.o3_matcher is not None:
            proto_emb_s4 = self.o3_matcher.encode_embed(proj_feats[0])

        return {
            'out_hw': out_hw,
            'norm_rgb': norm_rgb,
            'proj_feats': proj_feats,
            'enh_cached': enh_cached,
            'rgb_roof_logits': rgb_roof_logits,
            'l_rgb_s2': l_rgb_s2,
            'l_rgb_s4': l_rgb_s4,
            'center_pred': center_pred,
            'fg_map': fg_map,
            'proto_emb_s4': proto_emb_s4,
        }

    def step_with_cached_rgb(
        self,
        cache: dict,
        current_probability: torch.Tensor,
        last_change: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """复用已缓存纯影像静态特征，执行单轮条件纠错与多尺度接受判别。"""
        out_hw = cache['out_hw']
        proj_feats = list(cache['proj_feats'])
        enh_cached = cache['enh_cached']
        rgb_roof_logits = cache['rgb_roof_logits']
        rgb_prob = torch.sigmoid(rgb_roof_logits.detach())

        # O1 输入连续距离场（0 参数纯 GPU）
        d_prior = compute_prior_distance_field(current_probability, steps=8) if self.use_o1_birth else None
        if d_prior is not None:
            prior_in = torch.cat([current_probability, last_change, d_prior], dim=1)
        else:
            prior_in = torch.cat([current_probability, last_change], dim=1)
        prior_s2, prior_s4_to_s32 = self.prior_encoder(prior_in)

        # 双骨干（V3+）：高分局部偏移与细节分支交互
        local_s2 = None
        corr_feat = None
        if self.local_branch is not None:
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

        # 可选轻量 2D 偏移场预对齐（R3+）
        aligned_prob = current_probability
        warp_flow = None
        warp_gate = None
        if self.shift_warp is not None:
            if corr_feat is None:
                corr_feat = torch.zeros(
                    (proj_feats[0].shape[0], 16, proj_feats[0].shape[2], proj_feats[0].shape[3]),
                    device=proj_feats[0].device,
                    dtype=proj_feats[0].dtype,
                )
            aligned_prob, warp_flow, warp_gate = self.shift_warp(
                global_s4=proj_feats[0],
                prior_s4=prior_s4_to_s32[0],
                corr_feat=corr_feat,
                current_prob=current_probability,
            )

        dec_s4, dec_full = self.neck_decoder.decode(
            proj_feats=proj_feats,
            enh_cached=enh_cached,
            prior_feats_s4_to_s32=prior_s4_to_s32,
            out_hw=out_hw,
            local_s2=local_s2,
            raw_rgb_full=cache.get('norm_rgb'),
            current_full=aligned_prob,
        )

        # 组装专项模块附加空间信号
        extras: list[torch.Tensor] = []
        if d_prior is not None:
            extras.append(d_prior)
        if self.o2_head is not None:
            extras.append(cache['center_pred'].detach())
            extras.append(cache['fg_map'].detach())
        proto_maps = None
        if self.o3_matcher is not None:
            proto_maps = self.o3_matcher(cache['proto_emb_s4'], rgb_prob, aligned_prob, out_hw)
            extras.append(proto_maps)
        if self.shift_warp is not None:
            extras.append(aligned_prob)

        extra_full = torch.cat(extras, dim=1) if extras else None
        prop_in = torch.cat([dec_full, rgb_prob, current_probability, *extras], dim=1)

        # 修边通路（Refine，开启 ShiftWarp 时基于预对齐概率做精修）
        prop_out = self.proposal_head(prop_in)
        delta_raw = torch.tanh(prop_out[:, :1])
        gate = torch.sigmoid(prop_out[:, 1:2])
        base_prob = aligned_prob if self.shift_warp is not None else current_probability
        base_logit = prob_to_logit(base_prob, eps=0.02)
        refine_logit = base_logit + (gate.float() * self.logit_scale * delta_raw.float())
        refine_target = torch.sigmoid(refine_logit).to(current_probability.dtype)
        p_refine = base_prob + gate * (refine_target - base_prob)

        # 新建通路（O1 v1 软并集兼容 / v2 安全 logit 门控增量）
        birth_logit = None
        if self.birth_head is not None:
            birth_delta = self.birth_head(prop_in).float()
            birth_logit = self.birth_rgb_alpha.float() * rgb_roof_logits.detach().float() + birth_delta
            blank_factor = (1.0 - base_prob.float()).clamp(0.0, 1.0)
            if self.o1_version == 'v2':
                # logit 空间有界正向增量：初始偏置 -3.0 时几乎不扰动干净区，漏标区可平滑掀翻背景 logit
                birth_boost = blank_factor * (6.0 * torch.sigmoid(birth_logit))
                cand_logit = refine_logit + birth_boost
                candidate = torch.sigmoid(cand_logit).to(current_probability.dtype)
            else:
                p_birth = blank_factor * torch.sigmoid(birth_logit)
                candidate_f = (p_refine.float() + (1.0 - p_refine.float()) * p_birth).clamp(0.0, 1.0)
                candidate = candidate_f.to(current_probability.dtype)
                cand_logit = prob_to_logit(candidate_f, eps=1e-4)
        else:
            candidate = p_refine
            cand_logit = refine_logit

        raw_update = candidate - current_probability

        # 轻量化多尺度接受头
        if self.detach_accept_inputs:
            accept_logits = self.accept_head(
                dec_s4=dec_s4.detach(),
                proj_s4=proj_feats[0].detach(),
                proj_s8=proj_feats[1].detach(),
                proj_s16=proj_feats[2].detach(),
                rgb_prob=rgb_prob.detach(),
                current=current_probability.detach(),
                candidate=candidate.detach(),
                history=last_change.detach(),
                extra_full=extra_full.detach() if extra_full is not None else None,
            )
        else:
            accept_logits = self.accept_head(
                dec_s4=dec_s4,
                proj_s4=proj_feats[0],
                proj_s8=proj_feats[1],
                proj_s16=proj_feats[2],
                rgb_prob=rgb_prob,
                current=current_probability,
                candidate=candidate,
                history=last_change,
                extra_full=extra_full,
            )

        out = {
            'candidate': candidate,
            'candidate_logit': cand_logit,
            'delta': raw_update,
            'gate': gate,
            'accept_logits': accept_logits,
            'rgb_roof_logits': rgb_roof_logits,
        }
        if birth_logit is not None:
            out['birth_logit'] = birth_logit
        if warp_flow is not None:
            out['warp_flow'] = warp_flow
            out['warp_gate'] = warp_gate
        if cache['center_pred'] is not None:
            out['center_pred'] = cache['center_pred']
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
            return run_lite_episode(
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
        cache = self.encode_rgb(rgb)
        return self.step_with_cached_rgb(cache, current_probability, last_change)


DEFAULT_ACCEPT_RULE = {
    'add_minimum': 0.55,
    'erase_minimum': 0.55,
    'margin': 0.05,
}


def accept_permission(
    current: torch.Tensor,
    candidate: torch.Tensor,
    accept_logits: torch.Tensor,
    rule: dict[str, float],
    min_delta: float = 1e-3,
    round_index: int = 0,
) -> torch.Tensor:
    prob = accept_logits.detach().float().softmax(dim=1)
    r2_delta = float(rule.get('r2_delta', 0.0)) if round_index >= 1 else 0.0
    add_th = max(0.25, float(rule['add_minimum']) + r2_delta)
    erase_th = max(0.25, float(rule['erase_minimum']) + r2_delta)
    threshold = torch.where(candidate > current, add_th, erase_th)
    changed = (candidate - current).abs() >= min_delta
    return (
        torch.isfinite(accept_logits).all(dim=1, keepdim=True)
        & changed
        & (prob[:, :1] >= threshold)
        & ((prob[:, :1] - prob[:, 1:2]) >= rule['margin'])
    )


def pad_to_multiple(tensor: torch.Tensor, multiple: int = 32) -> tuple[torch.Tensor, tuple[int, int]]:
    _, _, h, w = tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (0, 0)
    return F.pad(tensor, (0, pad_w, 0, pad_h), mode='reflect'), (pad_h, pad_w)


def unpad_tensor(tensor: torch.Tensor, pad_hw: tuple[int, int]) -> torch.Tensor:
    pad_h, pad_w = pad_hw
    if pad_h == 0 and pad_w == 0:
        return tensor
    h, w = tensor.shape[-2:]
    return tensor[..., : h - pad_h, : w - pad_w]


def run_lite_episode(
    model: GLLightMambaCorrector,
    rgb: torch.Tensor,
    initial_probability: torch.Tensor,
    rounds: int = 2,
    use_accept_gate: bool = True,
    accept_rule: dict[str, float] | None = None,
    early_stop_tol: float = 1e-3,
    detach_between_rounds: bool = True,
    cached_rgb: dict | None = None,
) -> dict:
    """无参考多轮屋顶标注纠错闭环（支持传入预缓存 RGB 特征以加速校准网格搜索）。"""
    if rounds < 1:
        raise ValueError('rounds 必须 >= 1')
    rule = DEFAULT_ACCEPT_RULE if accept_rule is None else accept_rule

    orig_h, orig_w = rgb.shape[-2:]
    rgb_pad, pad_hw = pad_to_multiple(rgb, 32)
    cur_pad, _ = pad_to_multiple(initial_probability, 32)
    last_change = torch.zeros_like(cur_pad)

    cache = model.encode_rgb(rgb_pad) if cached_rgb is None else cached_rgb
    rgb_roof_logits = cache['rgb_roof_logits']

    states = [initial_probability]
    steps = []
    rounds_executed = 0
    active_samples = torch.ones((rgb_pad.shape[0], 1, 1, 1), dtype=torch.bool, device=rgb_pad.device)

    for idx in range(rounds):
        rounds_executed += 1
        out = model.step_with_cached_rgb(cache, cur_pad, last_change)
        candidate_pad = out['candidate']

        if use_accept_gate:
            allowed = accept_permission(cur_pad, candidate_pad, out['accept_logits'], rule, round_index=idx)
            if not model.training and early_stop_tol > 0:
                allowed = allowed & active_samples
            after_pad = torch.where(allowed, candidate_pad, cur_pad)
        else:
            allowed = torch.ones_like(cur_pad, dtype=torch.bool)
            if not model.training and early_stop_tol > 0:
                allowed = allowed & active_samples
                after_pad = torch.where(active_samples, candidate_pad, cur_pad)
            else:
                after_pad = candidate_pad

        actual_change = after_pad - cur_pad
        rec = {
            'index': idx,
            'before': unpad_tensor(cur_pad, pad_hw),
            'proposed_candidate': unpad_tensor(candidate_pad, pad_hw),
            'candidate_logit': unpad_tensor(out['candidate_logit'], pad_hw),
            'raw_delta': unpad_tensor(out['delta'], pad_hw),
            'gate': unpad_tensor(out['gate'], pad_hw),
            'accept_logits': unpad_tensor(out['accept_logits'], pad_hw),
            'gate_permitted': unpad_tensor(allowed, pad_hw),
            'after': unpad_tensor(after_pad, pad_hw),
        }
        if 'birth_logit' in out:
            rec['birth_logit'] = unpad_tensor(out['birth_logit'], pad_hw)
        if 'warp_flow' in out:
            rec['warp_flow'] = out['warp_flow']
            rec['warp_gate'] = out['warp_gate']
        for aux_key in (
            'ff_s4',
            'sam_distill_s16',
            'phys_offset_s4',
            'phys_facade_s4',
            'easy_logits_s4',
            'hard_logits_s4',
            'blank_out',
            'roi_records',
            'global_shift_out',
            'inst_lock_out',
        ):
            if aux_key in out:
                rec[aux_key] = out[aux_key]
        steps.append(rec)

        next_cur = after_pad.detach() if detach_between_rounds else after_pad
        next_hist = actual_change.detach() if detach_between_rounds else actual_change
        states.append(unpad_tensor(next_cur, pad_hw))

        cur_pad, last_change = next_cur, next_hist
        if not model.training and early_stop_tol > 0:
            per_sample_delta = actual_change.abs().amax(dim=(1, 2, 3), keepdim=True)
            active_samples = active_samples & (per_sample_delta >= early_stop_tol)
            if not bool(active_samples.any().item()):
                break

    final_prob = states[-1]
    assert final_prob.shape[-2:] == (orig_h, orig_w)
    res = {
        'probability': final_prob,
        'mask': (final_prob >= 0.5).to(final_prob.dtype),
        'rgb_roof_logits': unpad_tensor(rgb_roof_logits, pad_hw),
        'states': states,
        'steps': steps,
        'rounds_executed': rounds_executed,
    }
    if cache['center_pred'] is not None:
        res['center_pred'] = unpad_tensor(cache['center_pred'], pad_hw)
    return res
