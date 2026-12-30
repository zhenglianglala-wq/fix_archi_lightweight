"""OverLoCK-T + 冻结 DINOv3-ViT-S/16 高精度屋顶标注纠错网络与无参考多轮闭环接口。

支持严格单模块逐个消融开关（E1 -> E6）：
- use_dino (D1): 冻结 DINOv3-ViT-S/16 自监督编码器 + s8/s16/s32 零初始化门控语义注入；
- use_o1_birth (O1): 解耦空白区新建通路 BirthHead + 输入连续距离场 D_prior（无前置防御限制）；
- use_o2_center (O2): 四尺度 FPN 逐实例屋顶内距离/中心峰辅助头；
- use_o3_prototype (O3): DINOv3 原生特征空间的净化多原型正负对比匹配；
- use_h1_detail (H1): 高分浅层 stride 2 细节旁路（填补 OverLoCK-T 缺失的 stride 2 并激活 s2 冲突融合）；
- use_o4_decoupled_accept (O4): 动作解耦三路接受头（add_refine / add_birth / erase）。
"""
from __future__ import annotations

import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from unified_correction.backbones import GenericUNetDecoder, OverLoCKTEncoder
from unified_correction.model import MultiScaleRGBHead, PriorPyramidEncoder, _gn, _prob_to_logit

from .dinov3_vits16 import DinoSemanticInjector, FrozenDinoV3Adapter
from .modules import (
    DecoupledActionAcceptHead,
    DecoupledBirthHead,
    DinoPrototypeMatcher,
    InstanceCenterHead,
    ShallowDetailStem,
    compute_prior_distance_field,
)

DEFAULT_ACCEPT_RULE = {
    'add_minimum': 0.55,
    'erase_minimum': 0.55,
    'margin': 0.05,
}


class _DummyOverLoCKEncoder(nn.Module):
    """仅用于无 natten 本机 CPU 单元测试的同接口轻量替身（输出通道与 OverLoCK-T 逐一对齐）。"""

    out_channels = [3, 0, 64, 128, 256, 640]

    def __init__(self):
        super().__init__()
        self.s4 = nn.Sequential(nn.Conv2d(3, 64, 4, stride=4, bias=False), _gn(64), nn.SiLU(inplace=True))
        self.s8 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), _gn(128), nn.SiLU(inplace=True))
        self.s16 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), _gn(256), nn.SiLU(inplace=True))
        self.s32 = nn.Sequential(nn.Conv2d(256, 640, 3, stride=2, padding=1, bias=False), _gn(640), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, _, h, w = x.shape
        empty_s2 = x.new_empty((b, 0, h // 2, w // 2))
        f1 = self.s4(x)
        f2 = self.s8(f1)
        f3 = self.s16(f2)
        f4 = self.s32(f3)
        return [x, empty_s2, f1, f2, f3, f4]


class ConflictGatedFusionWithMap(nn.Module):
    """M4 冲突门控注意力融合（同时回传空间冲突度图供 O3 净化原型权重复用）。"""

    def __init__(self, img_channels: int, prior_channels: int):
        super().__init__()
        mid = max(16, min(64, img_channels // 4))
        self.img_q = nn.Sequential(nn.Conv2d(img_channels, mid, 1, bias=False), _gn(mid), nn.SiLU(inplace=True))
        self.prior_k = nn.Sequential(nn.Conv2d(prior_channels, mid, 1, bias=False), _gn(mid), nn.SiLU(inplace=True))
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

    def forward(self, img_feat: torch.Tensor, prior_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.img_q(img_feat)
        k = self.prior_k(prior_feat)
        conflict = self.conflict_gate(torch.cat([q, k, (q - k).abs()], dim=1))
        prior_fused = self.prior_v(torch.cat([img_feat, prior_feat], dim=1))
        img_boost = self.img_enhance(img_feat)
        mixed = conflict * img_boost + (1.0 - conflict) * prior_fused
        return img_feat + self.alpha * mixed, conflict


class OverLoCKDinoCorrector(nn.Module):
    """OverLoCK-T + 冻结 DINOv3-ViT-S/16 + O1/O2/O3/H1/O4 高精度屋顶标注纠错网络。"""

    def __init__(
        self,
        encoder_name: str = 'overlock_t',
        overlock_vendor_dir: str | None = None,
        overlock_pretrained_file: str | None = None,
        use_dino: bool = True,
        dino_weight_file: str | None = None,
        dino_embed_dim: int = 384,
        dino_depth: int = 12,
        dino_num_heads: int = 6,
        use_o1_birth: bool = False,
        use_o2_center: bool = False,
        use_o3_prototype: bool = False,
        use_h1_detail: bool = False,
        use_o4_decoupled_accept: bool = False,
        logit_scale: float = 8.0,
        detach_accept_inputs: bool = True,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.use_dino = bool(use_dino)
        self.use_o1_birth = bool(use_o1_birth)
        self.use_o2_center = bool(use_o2_center)
        self.use_o3_prototype = bool(use_o3_prototype)
        self.use_h1_detail = bool(use_h1_detail)
        self.use_o4_decoupled_accept = bool(use_o4_decoupled_accept)
        self.logit_scale = float(logit_scale)
        self.detach_accept_inputs = bool(detach_accept_inputs)

        if encoder_name == 'overlock_t':
            self.rgb_encoder = OverLoCKTEncoder(
                vendor_dir=overlock_vendor_dir,
                pretrained_file=overlock_pretrained_file,
            )
        elif encoder_name == 'dummy_overlock':
            self.rgb_encoder = _DummyOverLoCKEncoder()
        else:
            raise ValueError(f'不支持的主干名称: {encoder_name}')

        enc_channels = list(self.rgb_encoder.out_channels)
        # H1: 高分浅层 stride 2 细节旁路填补 enc_channels[1]
        if self.use_h1_detail:
            self.detail_stem = ShallowDetailStem(out_channels=32)
            enc_channels[1] = 32
        else:
            self.detail_stem = None

        self.enc_channels = enc_channels
        self.decoder = GenericUNetDecoder(enc_channels, decoder_channels=(256, 128, 64, 32, 16))

        # D1: 冻结 DINOv3-ViT-S/16 自监督编码器 + 多尺度零初始化门控注入
        if self.use_dino:
            layers = (dino_depth // 2 - 1, (3 * dino_depth) // 4 - 1, dino_depth - 1)
            self.dino_adapter = FrozenDinoV3Adapter(
                weight_path=dino_weight_file,
                extract_layers=layers,
                embed_dim=dino_embed_dim,
                depth=dino_depth,
                num_heads=dino_num_heads,
            )
            self.dino_injector = DinoSemanticInjector(
                ovl_s8_ch=enc_channels[3],
                ovl_s16_ch=enc_channels[4],
                ovl_s32_ch=enc_channels[5],
                dino_dim=dino_embed_dim,
            )
        else:
            self.dino_adapter = None
            self.dino_injector = None

        # 先验金字塔编码器：启用 O1 后增加连续距离场通道 (2 -> 3)
        prior_in_ch = 3 if self.use_o1_birth else 2
        self.prior_encoder = PriorPyramidEncoder(in_channels=prior_in_ch, out_channels=(16, 16, 32, 64, 64))
        self.fusions = nn.ModuleList([
            ConflictGatedFusionWithMap(ic, pc) if ic > 0 else nn.Identity()
            for ic, pc in zip(enc_channels[1:], self.prior_encoder.out_channels)
        ])

        # 四尺度 FPN 纯影像屋顶语义头
        self.rgb_head = MultiScaleRGBHead(
            stage_channels=(enc_channels[2], enc_channels[3], enc_channels[4], enc_channels[5]),
            fpn_dim=48,
        )

        # O2: 逐实例屋顶内距离/中心峰辅助头
        self.center_head = (
            InstanceCenterHead(
                stage_channels=(enc_channels[2], enc_channels[3], enc_channels[4], enc_channels[5]),
                fpn_dim=48,
            )
            if self.use_o2_center
            else None
        )

        # O3: DINOv3 原生特征空间净化多原型图内匹配（若未开 DINO 则退化使用 OverLoCK s16 特征）
        if self.use_o3_prototype:
            proto_feat_dim = dino_embed_dim if self.use_dino else enc_channels[4]
            self.proto_matcher = DinoPrototypeMatcher(
                feat_dim=proto_feat_dim,
                proj_dim=128,
                num_pos_protos=6,
                num_neg_protos=4,
            )
        else:
            self.proto_matcher = None

        # 经典已有标注邻域修边头 RefineHead
        self.proposal_head = nn.Sequential(
            nn.Conv2d(16 + 2, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )
        nn.init.normal_(self.proposal_head[-1].weight, std=0.05)
        with torch.no_grad():
            self.proposal_head[-1].bias.copy_(torch.tensor([0.0, -1.5]))

        # O1: 解耦空白区新建头 BirthHead（无前置防御/负偏置限制）
        if self.use_o1_birth:
            birth_in_ch = 16 + 1 + 1 + (1 if self.use_o2_center else 0) + (2 if self.use_o3_prototype else 0)
            self.birth_head = DecoupledBirthHead(in_channels=birth_in_ch)
        else:
            self.birth_head = None

        # 接受头（支持标准 2 动作或 O4 动作解耦 3 动作）
        accept_extra_ch = 0
        if self.use_o4_decoupled_accept:
            accept_extra_ch += 1  # dist_prior
            if self.use_o2_center:
                accept_extra_ch += 1  # center_prob
            if self.use_o3_prototype:
                accept_extra_ch += 2  # proto_map
        self.accept_head = DecoupledActionAcceptHead(
            dec_channels=16,
            img_c2=enc_channels[2],
            img_c3=enc_channels[3],
            img_c4=enc_channels[4],
            extra_channels=accept_extra_ch,
            decouple_birth_action=self.use_o4_decoupled_accept,
        )

        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def _keep_dino_frozen(self) -> None:
        if self.dino_adapter is not None:
            for p in self.dino_adapter.parameters():
                p.requires_grad = False
            self.dino_adapter.eval()

    def freeze_for_accept_stage(self) -> None:
        """阶段 2 专用：仅训练接受头，冻结其余所有参数。"""
        for name, p in self.named_parameters():
            p.requires_grad = name.startswith('accept_head.')
        self._keep_dino_frozen()

    def unfreeze_all(self) -> None:
        """阶段 1 专用：解冻除冻结 DINOv3 外的所有可训练参数。"""
        for p in self.parameters():
            p.requires_grad = True
        self._keep_dino_frozen()

    def train(self, mode: bool = True):
        super().train(mode)
        # 始终保持冻结 DINOv3 处于 eval()，同时保留 OverLoCK 内部 BatchNorm 的预训练统计量稳定
        if self.dino_adapter is not None:
            self.dino_adapter.eval()
        for m in self.rgb_encoder.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def encode_rgb(self, rgb: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        """多轮推理只调用一次：同步完成 OverLoCK-T + 冻结 DINOv3 + H1 细节流 + 纯影像头 + O2 中心头。"""
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('彩色影像应为 [B, 3, H, W]')
        norm_rgb = (rgb - self.rgb_mean) / self.rgb_std
        img_feats = list(self.rgb_encoder(norm_rgb))
        img_feats[0] = rgb

        if self.detail_stem is not None:
            img_feats[1] = self.detail_stem(norm_rgb)

        dino_norm_s16 = None
        if self.dino_adapter is not None and self.dino_injector is not None:
            dino_feats, dino_norm_s16 = self.dino_adapter(norm_rgb)
            img_feats[3], img_feats[4], img_feats[5] = self.dino_injector(
                img_feats[3], img_feats[4], img_feats[5], dino_feats
            )

        out_hw = rgb.shape[-2:]
        rgb_roof_logits = self.rgb_head(img_feats[2:6], out_hw)
        center_logits = self.center_head(img_feats[2:6], out_hw) if self.center_head is not None else None
        return {
            'img_feats': img_feats,
            'rgb_roof_logits': rgb_roof_logits,
            'center_logits': center_logits,
            'dino_norm_s16': dino_norm_s16,
        }

    def step_with_cached_rgb(
        self,
        cache: dict,
        current_probability: torch.Tensor,
        last_change: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        img_feats: list[torch.Tensor] = cache['img_feats']
        rgb_roof_logits: torch.Tensor = cache['rgb_roof_logits']
        center_logits: torch.Tensor | None = cache['center_logits']
        dino_norm_s16: torch.Tensor | None = cache['dino_norm_s16']

        dist_prior = compute_prior_distance_field(current_probability) if (self.use_o1_birth or self.use_o4_decoupled_accept) else None
        if self.use_o1_birth:
            prior_state = torch.cat([current_probability, last_change, dist_prior], dim=1)
        else:
            prior_state = torch.cat([current_probability, last_change], dim=1)
        prior_feats = self.prior_encoder(prior_state)

        rgb_prob_det = torch.sigmoid(rgb_roof_logits.detach())
        center_prob_det = torch.sigmoid(center_logits.detach()) if center_logits is not None else None

        fused_feats = [img_feats[0]]
        conflict_s16 = None
        for idx, (img_c, img_f, prior_f, fusion) in enumerate(
            zip(self.enc_channels[1:], img_feats[1:], prior_feats, self.fusions)
        ):
            if img_c > 0:
                ff, conf = fusion(img_f, prior_f)
                fused_feats.append(ff)
                if idx == 3:  # stride 16
                    conflict_s16 = conf
            else:
                fused_feats.append(img_f)

        dec_feat = self.decoder(fused_feats)

        # 1. 已有标注邻域修边通路 Refine
        prop_in = torch.cat([dec_feat, rgb_prob_det, current_probability], dim=1)
        prop_out = self.proposal_head(prop_in)
        delta_raw = torch.tanh(prop_out[:, :1])
        gate = torch.sigmoid(prop_out[:, 1:2])

        base_logit = _prob_to_logit(current_probability, eps=0.02)
        refine_logit = base_logit + (gate.float() * self.logit_scale * delta_raw.float())
        target_prob = torch.sigmoid(refine_logit).to(current_probability.dtype)
        p_refine = current_probability + gate * (target_prob - current_probability)

        # 2. O3: DINO 特征空间净化多原型对比响应图
        proto_map = None
        if self.proto_matcher is not None:
            proto_src = dino_norm_s16 if dino_norm_s16 is not None else F.normalize(img_feats[4].float(), dim=1, eps=1e-6).to(img_feats[4].dtype)
            proto_map = self.proto_matcher(proto_src, current_probability, rgb_prob_det, conflict_s16)

        # 3. O1: 解耦空白区新建通路 Birth（无 -3.89 负偏置与前置防御限制）
        birth_logits = None
        birth_prob = None
        if self.birth_head is not None:
            birth_parts = [dec_feat, rgb_prob_det, dist_prior]
            if center_prob_det is not None:
                birth_parts.append(center_prob_det)
            if proto_map is not None:
                birth_parts.append(proto_map)
            birth_logits, birth_prob = self.birth_head(torch.cat(birth_parts, dim=1))
            # 软并集：空白区直接由 p_birth 释放召回，已有前景区完全交由 p_refine
            blank_weight = (1.0 - current_probability).clamp(0.0, 1.0)
            candidate = (p_refine + (1.0 - p_refine) * blank_weight * birth_prob).clamp(0.0, 1.0)
            cand_logit = _prob_to_logit(candidate, eps=1e-4)
        else:
            candidate = p_refine.clamp(0.0, 1.0)
            cand_logit = refine_logit

        raw_update = candidate - current_probability

        # 4. 接受头
        extra_accept: list[torch.Tensor] | None = None
        if self.use_o4_decoupled_accept:
            extra_accept = [dist_prior]
            if center_prob_det is not None:
                extra_accept.append(center_prob_det)
            if proto_map is not None:
                extra_accept.append(proto_map)
            if self.detach_accept_inputs:
                extra_accept = [t.detach() for t in extra_accept]

        if self.detach_accept_inputs:
            accept_logits = self.accept_head(
                dec_feat=dec_feat.detach(),
                img_s2=img_feats[2].detach(),
                img_s3=img_feats[3].detach(),
                img_s4=img_feats[4].detach(),
                rgb_prob=rgb_prob_det.detach(),
                current=current_probability.detach(),
                candidate=candidate.detach(),
                history=last_change.detach(),
                extra_maps=extra_accept,
                dist_prior=dist_prior.detach() if dist_prior is not None else None,
            )
        else:
            accept_logits = self.accept_head(
                dec_feat=dec_feat,
                img_s2=img_feats[2],
                img_s3=img_feats[3],
                img_s4=img_feats[4],
                rgb_prob=rgb_prob_det,
                current=current_probability,
                candidate=candidate,
                history=last_change,
                extra_maps=extra_accept,
                dist_prior=dist_prior,
            )

        out = {
            'candidate': candidate,
            'candidate_logit': cand_logit,
            'refine_prob': p_refine,
            'delta': raw_update,
            'gate': gate,
            'accept_logits': accept_logits,
            'rgb_roof_logits': rgb_roof_logits,
        }
        if birth_logits is not None:
            out['birth_logits'] = birth_logits
            out['birth_prob'] = birth_prob
        if dist_prior is not None:
            out['dist_prior'] = dist_prior
        if proto_map is not None:
            out['proto_map'] = proto_map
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
        cache = self.encode_rgb(rgb)
        out = self.step_with_cached_rgb(cache, current_probability, last_change)
        if cache['center_logits'] is not None:
            out['center_logits'] = cache['center_logits']
        return out


def validate_accept_rule(rule: dict[str, float]) -> None:
    req = {'add_minimum', 'erase_minimum', 'margin'}
    if not req.issubset(set(rule)):
        raise ValueError('接受规则必须包含 add_minimum, erase_minimum, margin')
    for k in ('add_minimum', 'erase_minimum', 'margin', 'birth_minimum'):
        if k in rule:
            v = rule[k]
            if not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
                raise ValueError(f'接受规则阈值 {k} 必须为 [0, 1] 内的有限数')


def accept_permission(
    current: torch.Tensor,
    candidate: torch.Tensor,
    accept_logits: torch.Tensor,
    rule: dict[str, float],
    min_delta: float = 1e-3,
    dist_prior: torch.Tensor | None = None,
    birth_dist_threshold: float = 0.25,
) -> torch.Tensor:
    validate_accept_rule(rule)
    prob = accept_logits.detach().float().softmax(dim=1)
    is_add = candidate > current
    if 'birth_minimum' in rule and dist_prior is not None:
        add_thr = torch.where(
            dist_prior >= birth_dist_threshold,
            torch.full_like(current, float(rule['birth_minimum'])),
            torch.full_like(current, float(rule['add_minimum'])),
        )
        threshold = torch.where(is_add, add_thr, torch.full_like(current, float(rule['erase_minimum'])))
    else:
        threshold = torch.where(is_add, float(rule['add_minimum']), float(rule['erase_minimum']))
    changed = (candidate - current).abs() >= min_delta
    return (
        torch.isfinite(accept_logits).all(dim=1, keepdim=True)
        & changed
        & (prob[:, :1] >= threshold)
        & ((prob[:, :1] - prob[:, 1:2]) >= float(rule['margin']))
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


def run_episode(
    model: OverLoCKDinoCorrector,
    rgb: torch.Tensor,
    initial_probability: torch.Tensor,
    rounds: int = 2,
    use_accept_gate: bool = True,
    accept_rule: dict[str, float] | None = None,
    early_stop_tol: float = 1e-3,
    detach_between_rounds: bool = True,
) -> dict:
    if rounds < 1:
        raise ValueError('rounds 必须 >= 1')
    rule = DEFAULT_ACCEPT_RULE if accept_rule is None else accept_rule

    orig_h, orig_w = rgb.shape[-2:]
    rgb_pad, pad_hw = pad_to_multiple(rgb, 32)
    cur_pad, _ = pad_to_multiple(initial_probability, 32)
    last_change = torch.zeros_like(cur_pad)

    cache = model.encode_rgb(rgb_pad)
    states = [initial_probability]
    steps = []
    rounds_executed = 0

    for idx in range(rounds):
        rounds_executed += 1
        out = model.step_with_cached_rgb(cache, cur_pad, last_change)
        candidate_pad = out['candidate']

        if use_accept_gate:
            allowed = accept_permission(
                cur_pad,
                candidate_pad,
                out['accept_logits'],
                rule,
                dist_prior=out.get('dist_prior'),
            )
            after_pad = torch.where(allowed, candidate_pad, cur_pad)
        else:
            allowed = torch.ones_like(cur_pad, dtype=torch.bool)
            after_pad = candidate_pad

        actual_change = after_pad - cur_pad
        step_rec = {
            'index': idx,
            'before': unpad_tensor(cur_pad, pad_hw),
            'proposed_candidate': unpad_tensor(candidate_pad, pad_hw),
            'candidate_logit': unpad_tensor(out['candidate_logit'], pad_hw),
            'refine_prob': unpad_tensor(out['refine_prob'], pad_hw),
            'raw_delta': unpad_tensor(out['delta'], pad_hw),
            'gate': unpad_tensor(out['gate'], pad_hw),
            'accept_logits': unpad_tensor(out['accept_logits'], pad_hw),
            'gate_permitted': unpad_tensor(allowed, pad_hw),
            'after': unpad_tensor(after_pad, pad_hw),
        }
        if 'birth_logits' in out:
            step_rec['birth_logits'] = unpad_tensor(out['birth_logits'], pad_hw)
            step_rec['birth_prob'] = unpad_tensor(out['birth_prob'], pad_hw)
        if 'dist_prior' in out:
            step_rec['dist_prior'] = unpad_tensor(out['dist_prior'], pad_hw)
        steps.append(step_rec)

        next_cur = after_pad.detach() if detach_between_rounds else after_pad
        next_hist = actual_change.detach() if detach_between_rounds else actual_change
        states.append(unpad_tensor(next_cur, pad_hw))

        max_delta = float(actual_change.abs().max().item())
        cur_pad, last_change = next_cur, next_hist
        if not model.training and early_stop_tol > 0 and max_delta < early_stop_tol:
            break

    final_prob = states[-1]
    assert final_prob.shape[-2:] == (orig_h, orig_w)
    res = {
        'probability': final_prob,
        'mask': (final_prob >= 0.5).to(final_prob.dtype),
        'rgb_roof_logits': unpad_tensor(cache['rgb_roof_logits'], pad_hw),
        'states': states,
        'steps': steps,
        'rounds_executed': rounds_executed,
    }
    if cache['center_logits'] is not None:
        res['center_logits'] = unpad_tensor(cache['center_logits'], pad_hw)
    return res
