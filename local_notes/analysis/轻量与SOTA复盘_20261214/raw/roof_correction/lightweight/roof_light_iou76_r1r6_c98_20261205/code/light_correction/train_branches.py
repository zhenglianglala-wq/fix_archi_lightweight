"""5 条跨范式新分支统一训练、校准、审核与 99% IoU 交付闭环入口 (Branch A / B / C / D / E)。

严格单卡 GPU 1，与 R0-R6 共享完全一致的 BONAI 1024 (75.29% 初始交并比、clean_min_calib=0.983) 评估口径。
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parents[1]
for extra in (CODE_DIR, CODE_DIR / 'region_guard', CODE_DIR / 'iterative_correction'):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from light_correction.branches import (
    BranchAInstPolyCorrector,
    BranchBPromptSAMCorrector,
    BranchCBridgeFlowCorrector,
    BranchDPhys3DDistillCorrector,
    SparseROI2xRefiner,
    apply_sparse_roi_2x_refinement,
    compute_oracle_review_curve,
    frame_field_alignment_loss,
)
from light_correction.losses import GLLightCorrectionLoss, proposal_correction_loss, rgb_auxiliary_loss
from light_correction.mild_corrupt import (
    DualTierRoofEpisodes,
    MODES,
    collate_lite_episodes,
    compute_instance_center_target,
    compute_prior_inst_ids,
    compute_shift_gt_s4,
    corrupt_mild_85,
)
from light_correction.multi_dataset import ImageMaskRoofEpisodes
from light_correction.model import (
    DEFAULT_ACCEPT_RULE,
    GLLightMambaCorrector,
    accept_permission,
    pad_to_multiple,
    run_lite_episode,
    unpad_tensor,
)
from light_correction.train_lite import (
    _add_counts,
    _build_bonai_val_loader,
    _build_calibration_grid,
    _compute_3ds_macro,
    _empty_counts,
    _eval_ext_datasets,
    _make_loader,
    _summarize_totals,
    benchmark_latency_1024,
    calibrate_grid_fast,
    evaluate_loader,
    evaluate_tta4_r1_nogate,
)
from legacy import (
    PROJECT_ROOT,
    atomic_checkpoint,
    configure_runtime,
    counts,
    materialize_batch,
    seed_everything,
    write_json,
)
from data import corrupt_input as corrupt_severe_fn
from guard_runtime import prepare_partition


# =============================================================================
# 辅助：Branch B 冻结 SAM ViT-B 边界特征教师（自动适配 512 尺寸，缺依赖时安全回退）
# =============================================================================

class _FrozenSAMTeacher(torch.nn.Module):
    def __init__(self, sam_repo: str, sam_ckpt: str, device: torch.device):
        super().__init__()
        self.ready = False
        self.encoder = None
        if not sam_repo or not sam_ckpt or not Path(sam_ckpt).exists():
            return
        try:
            for p in (sam_repo, str(Path(sam_repo) / 'segment-anything')):
                if p not in sys.path and Path(p).exists():
                    sys.path.insert(0, p)
            from segment_anything import sam_model_registry
            sam = sam_model_registry['vit_b'](checkpoint=sam_ckpt)
            enc = sam.image_encoder
            # 若输入为 512x512（patch=16 -> 32x32），将 64x64 pos_embed 插值到 32x32 加速 4x
            if hasattr(enc, 'pos_embed') and enc.pos_embed is not None and enc.pos_embed.shape[1] == 64:
                pe = enc.pos_embed.data.permute(0, 3, 1, 2)
                pe32 = F.interpolate(pe, size=(32, 32), mode='bicubic', align_corners=False)
                enc.pos_embed = torch.nn.Parameter(pe32.permute(0, 2, 3, 1).contiguous(), requires_grad=False)
                enc.img_size = 512
            enc.eval().to(device)
            for p in enc.parameters():
                p.requires_grad = False
            self.encoder = enc
            self.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53], device=device).view(1, 3, 1, 1) / 255.0)
            self.register_buffer('std', torch.tensor([58.395, 57.12, 57.375], device=device).view(1, 3, 1, 1) / 255.0)
            self.ready = True
            print(f'>>> [Branch B] Loaded frozen SAM ViT-B teacher (512 mode) from {sam_ckpt}', flush=True)
        except Exception as exc:
            print(f'>>> [Branch B] SAM ViT-B teacher unavailable ({exc}), training TwoWayPromptMaskDecoder standalone.', flush=True)

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor) -> torch.Tensor | None:
        if not self.ready or self.encoder is None:
            return None
        x = (rgb - self.mean) / self.std
        if x.shape[-2:] != (512, 512):
            x = F.interpolate(x, size=(512, 512), mode='bilinear', align_corners=False)
        return self.encoder(x)  # [B, 256, 32, 32]


# =============================================================================
# 辅助：Branch D 同步裁剪的 BONAI 3D 偏移矢量 + 纯立面 + 精度线软标签数据集
# =============================================================================

class Phys3DAndTeacherBONAIDataset(Dataset):
    """在 DualTierRoofEpisodes 基础上 100% 像素/翻转精确对齐加载 3D offset_s4、facade_s4 与精度线 teacher_prob。"""

    def __init__(
        self,
        cache: str | Path,
        project_root: Path,
        settings: dict,
        excluded_groups: list[str],
        phys3d_dir: str | None = None,
        teacher_dir: str | None = None,
        clean_every: int = 4,
        epoch: int = 0,
        functional_test: bool = False,
        return_center_target: bool = False,
        return_instances: bool = False,
        return_shift_target: bool = False,
    ):
        self.cache = Path(cache)
        self.project_root = Path(project_root)
        self.settings = dict(settings)
        self.clean_every = int(clean_every)
        self.epoch = int(epoch)
        self.return_center_target = bool(return_center_target)
        self.return_instances = bool(return_instances)
        self.return_shift_target = bool(return_shift_target)
        manifest = json.loads((self.cache / 'manifest.json').read_text(encoding='utf-8'))
        excl = set(excluded_groups)
        self.records = [r for r in manifest['splits']['train'] if r['group'] not in excl]
        if functional_test:
            self.records = self.records[:2]
        self.repeats = 1 if functional_test else int(settings.get('train_crops_per_image', 2))

        self.phys3d_dir = Path(phys3d_dir) if phys3d_dir and Path(phys3d_dir).exists() else None
        self.phys3d_files = (
            json.loads((self.phys3d_dir / 'phys3d_index.json').read_text(encoding='utf-8')).get('files', {})
            if self.phys3d_dir and (self.phys3d_dir / 'phys3d_index.json').exists()
            else {}
        )
        self.teacher_dir = Path(teacher_dir) if teacher_dir and Path(teacher_dir).exists() else None
        self.teacher_files = (
            json.loads((self.teacher_dir / 'teacher_index.json').read_text(encoding='utf-8')).get('files', {})
            if self.teacher_dir and (self.teacher_dir / 'teacher_index.json').exists()
            else {}
        )

    def __len__(self) -> int:
        return len(self.records) * self.repeats

    def __getitem__(self, index: int) -> dict:
        original = index
        image_index, crop_index = divmod(index, self.repeats)
        seed = self.settings['seed'] + self.epoch * 100003 + image_index * 1009 + crop_index * 107
        rng = np.random.default_rng(seed)
        mode = MODES[int(rng.integers(len(MODES)))]

        record = self.records[image_index]
        fname = Path(record['image']).name
        with np.load(self.cache / record['cache_file']) as arrays:
            instances = arrays['instances'].copy()
            valid = arrays['valid'].astype(bool)
            centers = arrays['centers']
        with Image.open(self.project_root / 'datasets/BONAI' / record['image']) as img:
            rgb = np.asarray(img.convert('RGB'))

        height, width = instances.shape
        side = int(self.settings['patch_size'])
        if len(centers) and crop_index % 4 != 3:
            cx, cy = centers[int(rng.integers(len(centers)))]
            cx, cy = cx + rng.uniform(-side / 4, side / 4), cy + rng.uniform(-side / 4, side / 4)
        else:
            cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        # 对齐到 4 像素网格，确保 s4 物理图严格像素对齐
        x = (int(np.clip(cx - side / 2, 0, width - side)) // 4) * 4
        y = (int(np.clip(cy - side / 2, 0, height - side)) // 4) * 4

        rgb_c = rgb[y : y + side, x : x + side]
        inst_c = instances[y : y + side, x : x + side]
        valid_c = valid[y : y + side, x : x + side]
        ref_c = (inst_c > 0).astype(np.float32)

        is_clean = self.clean_every > 0 and ((original + self.epoch) % self.clean_every == 0)
        if is_clean:
            prior_c = ref_c.copy()
            events_c = []
            mode = 'clean'
        else:
            c_rng = np.random.default_rng(seed + 9000001 + MODES.index(mode) * 101)
            prior_c, events_c = corrupt_mild_85(inst_c, valid_c, c_rng, mode)
        prior_iids_c = compute_prior_inst_ids(inst_c, events_c, prior_c) if self.return_instances else None
        shift_pack_c = compute_shift_gt_s4(inst_c, events_c, prior_c, stride=4) if self.return_shift_target else None

        s4 = side // 4
        x4, y4 = x // 4, y // 4
        off_c = np.zeros((2, s4, s4), dtype=np.float32)
        fac_c = np.zeros((s4, s4), dtype=np.float32)
        has_phys = 0.0
        if fname in self.phys3d_files and self.phys3d_dir is not None:
            with np.load(self.phys3d_dir / self.phys3d_files[fname]) as pz:
                off_c = pz['offset_s4'][:, y4 : y4 + s4, x4 : x4 + s4].astype(np.float32)
                fac_c = pz['facade_s4'][y4 : y4 + s4, x4 : x4 + s4].astype(np.float32)
                has_phys = 1.0

        tea_c = np.full((s4, s4), -1.0, dtype=np.float32)
        if fname in self.teacher_files and self.teacher_dir is not None:
            t_img = cv2.imread(str(self.teacher_dir / self.teacher_files[fname]), cv2.IMREAD_GRAYSCALE)
            if t_img is not None:
                # teacher_s2 -> 裁对应区域再缩到 s4
                x2, y2, s2 = x // 2, y // 2, side // 2
                crop_t = t_img[y2 : y2 + s2, x2 : x2 + s2]
                tea_c = cv2.resize(crop_t, (s4, s4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        center_c = compute_instance_center_target(inst_c) if self.return_center_target else None

        flip_x = rng.random() < 0.5
        flip_y = rng.random() < 0.5

        def aug(arr: np.ndarray) -> np.ndarray:
            if flip_x:
                arr = arr[..., ::-1]
            if flip_y:
                arr = arr[..., ::-1, :]
            return arr.copy()

        off_a = aug(off_c)
        if flip_x:
            off_a[0] = -off_a[0]
        if flip_y:
            off_a[1] = -off_a[1]

        item = {
            'rgb': torch.from_numpy(aug(rgb_c.transpose(2, 0, 1))).float() / 255.0,
            'initial': torch.from_numpy(aug(prior_c))[None],
            'reference': torch.from_numpy(aug(ref_c))[None],
            'valid': torch.from_numpy(aug(valid_c))[None].float(),
            'offset_s4': torch.from_numpy(off_a),
            'facade_s4': torch.from_numpy(aug(fac_c))[None],
            'has_phys': torch.tensor([has_phys], dtype=torch.float32),
            'teacher_s4': torch.from_numpy(aug(tea_c))[None],
            'mode': mode,
            'source': record['image'],
        }
        if center_c is not None:
            item['center_target'] = torch.from_numpy(aug(center_c))[None]
        if self.return_instances and prior_iids_c is not None:
            item['gt_instances'] = torch.from_numpy(aug(inst_c).astype(np.int32))
            item['prior_inst_ids'] = torch.from_numpy(aug(prior_iids_c).astype(np.int32))
        if shift_pack_c is not None:
            st, sa, sw = shift_pack_c
            st_a = aug(st)
            if flip_x:
                st_a[0] = -st_a[0]
            if flip_y:
                st_a[1] = -st_a[1]
            item['shift_target_s4'] = torch.from_numpy(st_a)
            item['shift_active_s4'] = torch.from_numpy(aug(sa))
            item['shift_weight_s4'] = torch.from_numpy(aug(sw))
        return item


def _collate_branch(items: list[dict]) -> dict:
    out = {}
    for k in items[0].keys():
        if isinstance(items[0][k], torch.Tensor):
            out[k] = np.stack([it[k].numpy() for it in items])
        else:
            out[k] = [it[k] for it in items]
    return out


# =============================================================================
# 通用：计算带 99% IoU 交付闭环曲线的 1024 审核报告
# =============================================================================

@torch.no_grad()
def evaluate_with_oracle_curve(
    model,
    loader,
    device: torch.device,
    rounds: int,
    rule: dict[str, float],
    precision: str,
) -> dict:
    model.eval()
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if device.type == 'cuda' and precision == 'bfloat16'
        else nullcontext()
    )
    probs_all, refs_all, vals_all = [], [], []
    for batch in loader:
        batch = materialize_batch(batch)
        rgb = batch['rgb'].to(device)
        initial = batch['initial'].to(device)
        with amp_ctx:
            res = run_lite_episode(model, rgb, initial, rounds=rounds, use_accept_gate=True, accept_rule=rule)
        p_np = res['probability'][:, 0].float().cpu().numpy()
        r_np = batch['reference'][:, 0].numpy()
        v_np = batch['valid'][:, 0].numpy() > 0.5
        modes = batch['mode']
        for i, m in enumerate(modes):
            if m != 'clean':
                probs_all.append(p_np[i])
                refs_all.append(r_np[i])
                vals_all.append(v_np[i])
    return compute_oracle_review_curve(probs_all, refs_all, vals_all, tile_size=128)


# =============================================================================
# 通用单阶段训练器（支持 Branch A / B / C / D）
# =============================================================================

def _train_branch_abcd(
    branch: str,
    model,
    args,
    config: dict,
    settings: dict,
    partition: dict,
    run_dir: Path,
    device: torch.device,
    multi_manifest: dict | None,
) -> None:
    loss_fn = GLLightCorrectionLoss(**config['loss_weights']).to(device)
    sam_teacher = (
        _FrozenSAMTeacher(args.sam_repo, args.sam_checkpoint, device)
        if branch == 'b'
        else None
    )

    calib_512_settings = dict(settings)
    calib_512_settings['batch_per_gpu'] = 1 if args.functional_test else int(config.get('eval_batch_512', 8))
    calib_512_loader = _build_bonai_val_loader(
        args.cache, calib_512_settings, partition['calibration_groups'], config['excluded_groups'], 'mild85'
    )

    def _run_stage(stage_name: str, epochs: int, lr: float, eval_use_gate: bool) -> Path:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=config['weight_decay'])
        est_n = (
            2
            if args.functional_test
            else (8024 if (multi_manifest is not None and (multi_manifest.get('whu_train') or multi_manifest.get('inria_train'))) else 4824)
        )
        steps_per_ep = max(1, est_n // (settings['batch_per_gpu'] * settings['gradient_accumulation']))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)
        amp_ctx = (
            torch.amp.autocast('cuda', dtype=torch.bfloat16)
            if device.type == 'cuda' and config['precision'] == 'bfloat16'
            else nullcontext()
        )
        patience = int(config.get('early_stop_patience', 6))
        min_epochs = int(config.get('early_stop_min_epochs', 12)) if (stage_name == 'stage1_proposal' and not args.functional_test) else 0
        corr_w = float(config.get('early_stop_corrupted_weight', 0.75))
        clean_floor = float(config.get('early_stop_clean_floor', 0.975))
        best_score = -1.0
        no_improve = 0
        best_path = run_dir / f'best_{stage_name}.pt'
        hist_path = run_dir / 'history.jsonl'

        need_center = bool(config['model'].get('use_o2_center_fg', False)) and (stage_name == 'stage1_proposal')
        need_shift = (branch == 'a') and (stage_name == 'stage1_proposal')

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            ext_parts = []
            if multi_manifest is not None and (multi_manifest.get('whu_train') or multi_manifest.get('inria_train')):
                whu_cap = 2 if args.functional_test else int(config.get('whu_train_per_epoch', 1600))
                inria_cap = 2 if args.functional_test else int(config.get('inria_train_per_epoch', 1600))
                clean_r = float(config.get('mild85_train_clean_ratio', 0.25))
                if multi_manifest.get('whu_train'):
                    ext_parts.append(
                        ImageMaskRoofEpisodes(
                            items=multi_manifest['whu_train'],
                            corrupt_severe_fn=corrupt_severe_fn,
                            seed=config['seed'] + 101,
                            epoch=epoch - 1,
                            training=True,
                            severity='mild85',
                            clean_ratio=clean_r,
                            mild_ratio=1.0 - clean_r,
                            return_center_target=need_center,
                            return_shift_target=need_shift,
                            return_phys_dummy=(branch == 'd'),
                            patch_size=int(settings['patch_size']),
                            max_samples_per_epoch=whu_cap,
                        )
                    )
                if multi_manifest.get('inria_train'):
                    ext_parts.append(
                        ImageMaskRoofEpisodes(
                            items=multi_manifest['inria_train'],
                            corrupt_severe_fn=corrupt_severe_fn,
                            seed=config['seed'] + 202,
                            epoch=epoch - 1,
                            training=True,
                            severity='mild85',
                            clean_ratio=clean_r,
                            mild_ratio=1.0 - clean_r,
                            return_center_target=need_center,
                            return_shift_target=need_shift,
                            return_phys_dummy=(branch == 'd'),
                            patch_size=int(settings['patch_size']),
                            max_samples_per_epoch=inria_cap,
                        )
                    )

            if branch == 'd':
                bonai_ds = Phys3DAndTeacherBONAIDataset(
                    cache=args.cache,
                    project_root=PROJECT_ROOT,
                    settings=settings,
                    excluded_groups=config['excluded_groups'],
                    phys3d_dir=args.phys3d_dir,
                    teacher_dir=args.teacher_dir,
                    clean_every=int(config.get('clean_every', 4)),
                    epoch=epoch - 1,
                    functional_test=args.functional_test,
                    return_center_target=need_center,
                )
                ds = ConcatDataset([bonai_ds, *ext_parts]) if ext_parts else bonai_ds
                loader = DataLoader(
                    ds,
                    batch_size=settings['batch_per_gpu'],
                    shuffle=True,
                    num_workers=0 if args.functional_test else min(2, settings['workers_per_gpu']),
                    collate_fn=_collate_branch,
                    pin_memory=torch.cuda.is_available(),
                    multiprocessing_context='spawn' if (not args.functional_test and settings['workers_per_gpu'] > 0) else None,
                )
            else:
                bonai_ds = DualTierRoofEpisodes(
                    cache=args.cache,
                    project_root=PROJECT_ROOT,
                    split='train',
                    settings=settings,
                    corrupt_severe_fn=corrupt_severe_fn,
                    training=True,
                    include_clean=False,
                    clean_every=int(config.get('clean_every', 4)),
                    severity='mild85',
                    excluded_groups=config['excluded_groups'],
                    epoch=epoch - 1,
                    return_center_target=need_center,
                    return_shift_target=need_shift,
                )
                ds = ConcatDataset([bonai_ds, *ext_parts]) if ext_parts else bonai_ds
                loader = _make_loader(ds, settings['batch_per_gpu'], 0 if args.functional_test else min(2, settings['workers_per_gpu']), shuffle=True)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            n_batches = 0
            cur_accum = int(settings['gradient_accumulation'])

            for step_idx, batch in enumerate(loader, start=1):
                rgb = torch.as_tensor(batch['rgb']).to(device, non_blocking=True)
                initial = torch.as_tensor(batch['initial']).to(device, non_blocking=True)
                reference = torch.as_tensor(batch['reference']).to(device, non_blocking=True)
                valid = torch.as_tensor(batch['valid']).to(device, non_blocking=True)
                center_t = (
                    torch.as_tensor(batch['center_target']).to(device, non_blocking=True)
                    if 'center_target' in batch
                    else None
                )

                with amp_ctx:
                    if branch == 'c' and stage_name == 'stage1_proposal':
                        # Rectified Bridge Flow 训练：随机时间 t，预测速度场 v = x1 - x0 + 端点一致性
                        rgb_pad, pad_hw = pad_to_multiple(rgb, 32)
                        x0_pad, _ = pad_to_multiple(initial, 32)
                        x1_pad, _ = pad_to_multiple(reference, 32)
                        val_pad, _ = pad_to_multiple(valid, 32)
                        cache = model.encode_rgb(rgb_pad)
                        t_val = torch.rand((rgb.shape[0],), device=device, dtype=torch.float32) * 0.96 + 0.02
                        t_4d = t_val.view(-1, 1, 1, 1)
                        x_t = ((1.0 - t_4d) * x0_pad.float() + t_4d * x1_pad.float()).to(rgb.dtype)
                        vel, _, _, _ = model.predict_velocity(cache, x_t, x0_pad, t_val)
                        v_target = x1_pad.float() - x0_pad.float()
                        is_wrong = ((x0_pad >= 0.5) != (x1_pad >= 0.5)).float()
                        w_vel = (1.0 + 2.0 * is_wrong) * (val_pad > 0.5).float()
                        loss_vel = (F.smooth_l1_loss(vel, v_target, beta=0.1, reduction='none') * w_vel).sum() / w_vel.sum().clamp_min(1.0)
                        x1_hat = (x_t.float() + (1.0 - t_4d) * vel).clamp(0.0, 1.0)
                        x1_hat_unp = unpad_tensor(x1_hat, pad_hw)
                        loss_end = proposal_correction_loss(
                            current=initial,
                            candidate=x1_hat_unp,
                            candidate_logit=torch.logit(x1_hat_unp.clamp(1e-4, 1.0 - 1e-4)),
                            reference=reference,
                            valid=valid,
                            error_focus_weight=3.0,
                            clean_preserve_weight=0.4,
                        )
                        loss_rgb = rgb_auxiliary_loss(unpad_tensor(cache['rgb_roof_logits'], pad_hw), reference, valid)
                        loss = loss_rgb + 1.5 * loss_vel + 0.8 * loss_end
                    else:
                        use_gate_rollout = (stage_name == 'stage2_accept') and (step_idx % 2 == 0)
                        eval_rounds = 1 if branch == 'c' else int(config['rounds'])
                        res = model(
                            rgb,
                            initial,
                            run_rollout=True,
                            rounds=eval_rounds,
                            use_accept_gate=use_gate_rollout,
                            accept_rule=config['default_accept_rule'],
                            early_stop_tol=0.0,
                            detach_between_rounds=True,
                        )
                        lstage = 'accept_only' if stage_name == 'stage2_accept' else 'joint'
                        loss, _ = loss_fn(res, reference, valid, stage=lstage, center_target=center_t)

                        if stage_name == 'stage1_proposal':
                            if branch == 'a':
                                st0 = res['steps'][0]
                                if 'ff_s4' in st0:
                                    loss = loss + 0.15 * frame_field_alignment_loss(st0['ff_s4'], reference, valid)
                                # 显式实例刚体偏移直接监督（打破 grid_sample 大位移局部梯度弱瓶颈，推理 0 依赖）
                                if 'warp_flow' in st0 and 'shift_target_s4' in batch:
                                    st_gt = torch.as_tensor(batch['shift_target_s4']).to(device, non_blocking=True)
                                    sa_gt = torch.as_tensor(batch['shift_active_s4']).to(device, non_blocking=True)
                                    sw_gt = torch.as_tensor(batch['shift_weight_s4']).to(device, non_blocking=True)
                                    pf = st0['warp_flow'].float()
                                    pg = st0['warp_gate'].float().clamp(1e-5, 1.0 - 1e-5)
                                    if pf.shape[-2:] != st_gt.shape[-2:]:
                                        pf = F.interpolate(pf, size=st_gt.shape[-2:], mode='bilinear', align_corners=False)
                                        pg = F.interpolate(pg, size=st_gt.shape[-2:], mode='bilinear', align_corners=False).clamp(1e-5, 1.0 - 1e-5)
                                    if sw_gt.sum() > 1.0:
                                        with torch.amp.autocast('cuda', enabled=False):
                                            flow_l = (F.smooth_l1_loss(pf / 16.0, st_gt.float() / 16.0, beta=0.15, reduction='none') * sw_gt.float()).sum() / (sw_gt.float().sum() * 2.0).clamp_min(1.0)
                                            gate_l = (F.binary_cross_entropy(pg, sa_gt.float(), reduction='none') * sw_gt.float()).sum() / sw_gt.float().sum().clamp_min(1.0)
                                        loss = loss + 0.40 * (flow_l + 0.35 * gate_l)
                            elif branch == 'b' and sam_teacher is not None and sam_teacher.ready and 'sam_distill_s16' in res['steps'][0]:
                                with torch.no_grad():
                                    sam_f = sam_teacher(rgb)
                                if sam_f is not None:
                                    stu_f = res['steps'][0]['sam_distill_s16'].float()
                                    if stu_f.shape[-2:] != sam_f.shape[-2:]:
                                        sam_f = F.interpolate(sam_f.float(), size=stu_f.shape[-2:], mode='bilinear', align_corners=False)
                                    cos_loss = (1.0 - F.cosine_similarity(stu_f, sam_f.float(), dim=1)).mean()
                                    loss = loss + 0.25 * cos_loss
                            elif branch == 'd':
                                st0 = res['steps'][0]
                                if 'phys_offset_s4' in st0 and 'offset_s4' in batch:
                                    off_t = torch.as_tensor(batch['offset_s4']).to(device, non_blocking=True)
                                    fac_t = torch.as_tensor(batch['facade_s4']).to(device, non_blocking=True)
                                    has_p = torch.as_tensor(batch['has_phys']).to(device, non_blocking=True).view(-1, 1, 1, 1)
                                    ref_s4 = (F.avg_pool2d(reference.float(), 4, 4) >= 0.5).float() * has_p
                                    if ref_s4.sum() > 1.0:
                                        pred_off = st0['phys_offset_s4'].float()
                                        if pred_off.shape[-2:] != off_t.shape[-2:]:
                                            pred_off = F.interpolate(pred_off, size=off_t.shape[-2:], mode='bilinear', align_corners=False)
                                        off_loss = (F.smooth_l1_loss(pred_off / 16.0, off_t.float() / 16.0, beta=0.2, reduction='none') * ref_s4).sum() / (ref_s4.sum() * 2.0).clamp_min(1.0)
                                        loss = loss + 0.15 * off_loss
                                    if has_p.sum() > 0.5:
                                        pred_fac = st0['phys_facade_s4'].float()
                                        if pred_fac.shape[-2:] != fac_t.shape[-2:]:
                                            pred_fac = F.interpolate(pred_fac, size=fac_t.shape[-2:], mode='bilinear', align_corners=False)
                                        val_s4 = (F.avg_pool2d(valid.float(), 4, 4) > 0.5).float() * has_p
                                        fac_w = (1.0 + 3.0 * fac_t.float()) * val_s4
                                        fac_bce = F.binary_cross_entropy_with_logits(pred_fac, fac_t.float(), reduction='none')
                                        loss = loss + 0.25 * ((fac_bce * fac_w).sum() / fac_w.sum().clamp_min(1.0))
                                if 'teacher_s4' in batch:
                                    tea_t = torch.as_tensor(batch['teacher_s4']).to(device, non_blocking=True)
                                    has_tea = (tea_t >= 0.0).float()
                                    if has_tea.sum() > 1.0:
                                        stu_rgb_s4 = F.avg_pool2d(res['rgb_roof_logits'].float(), 4, 4)
                                        if stu_rgb_s4.shape[-2:] != tea_t.shape[-2:]:
                                            stu_rgb_s4 = F.interpolate(stu_rgb_s4, size=tea_t.shape[-2:], mode='bilinear', align_corners=False)
                                        kd = F.binary_cross_entropy_with_logits(stu_rgb_s4, tea_t.clamp(0.0, 1.0), reduction='none')
                                        loss = loss + 0.35 * ((kd * has_tea).sum() / has_tea.sum().clamp_min(1.0))

                    loss_scaled = loss / cur_accum

                loss_scaled.backward()
                loss_acc += float(loss.detach().item())
                n_batches += 1
                if step_idx % cur_accum == 0 or step_idx == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, config['gradient_clip'])
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            val_rounds = 1 if branch == 'c' else int(config['max_rounds_eval'])
            val_res = evaluate_loader(
                model, calib_512_loader, device, rounds=val_rounds, use_accept_gate=eval_use_gate,
                rule=config['default_accept_rule'], precision=config['precision']
            )
            elapsed = time.time() - t0
            corr_v = float(val_res['final_corrupted_macro_iou'])
            clean_v = float(val_res['clean_iou'])
            score = corr_w * corr_v + (1.0 - corr_w) * clean_v
            if clean_floor > 0.0 and clean_v < clean_floor:
                score -= (clean_floor - clean_v) * 2.0
            rec = {
                'stage': stage_name,
                'epoch': epoch,
                'train_loss': round(loss_acc / max(n_batches, 1), 5),
                'corrupted_iou': corr_v,
                'clean_iou': clean_v,
                'rgb_only_iou': val_res['rgb_only_iou'],
                'selection_score': round(score, 6),
                'elapsed_sec': round(elapsed, 2),
            }
            with hist_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            print(
                f'[branch_{branch} {stage_name} {epoch}/{epochs}] loss={rec["train_loss"]:.4f} '
                f'corrupted={corr_v:.4f} clean={clean_v:.4f} rgb={rec["rgb_only_iou"]:.4f} '
                f'score={score:.4f} ({elapsed:.1f}s)',
                flush=True,
            )
            if score > best_score + 1e-4:
                best_score = score
                no_improve = 0
                atomic_checkpoint(best_path, {'model': model.state_dict(), 'config': config, 'branch': branch, 'epoch': epoch, 'score': score})
                atomic_checkpoint(run_dir / 'best.pt', {'model': model.state_dict(), 'config': config, 'branch': branch, 'epoch': epoch, 'score': score})
            else:
                no_improve += 1
                if patience > 0 and epoch >= min_epochs and no_improve >= patience:
                    print(f'[branch_{branch} {stage_name}] 连续 {no_improve} 轮未提升，触发早停。', flush=True)
                    break
        return best_path

    if not args.eval_only:
        model.unfreeze_all()
        best_s1 = _run_stage('stage1_proposal', 1 if args.functional_test else int(config.get('proposal_epochs', 30)), float(config['learning_rate']), False)
        accept_ep = 1 if args.functional_test else int(config.get('accept_epochs', 6))
        if accept_ep > 0:
            if best_s1.exists():
                model.load_state_dict(torch.load(best_s1, map_location='cpu', weights_only=False)['model'], strict=True)
            model.freeze_for_accept_stage()
            _run_stage('stage2_accept', accept_ep, float(config.get('accept_learning_rate', config['learning_rate'])), True)
            model.unfreeze_all()

    best_ckpt = run_dir / 'best.pt'
    if best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location='cpu', weights_only=False)['model'], strict=True)

    # 1024 校准 + 独立审核 + 延迟 + 99% IoU 交付闭环曲线
    native_settings = dict(settings)
    native_settings.update(patch_size=config['native_eval_size'], batch_per_gpu=1 if args.functional_test else int(config.get('eval_batch_1024', 4)), validation_crops_per_image=1)
    calib_m85 = _build_bonai_val_loader(args.cache, native_settings, partition['calibration_groups'], config['excluded_groups'], 'mild85')
    audit_m85 = _build_bonai_val_loader(args.cache, native_settings, partition['audit_groups'], config['excluded_groups'], 'mild85')

    eval_rounds = 1 if branch == 'c' else int(config['max_rounds_eval'])
    clean_min_calib = float(config.get('clean_min_calib', 0.983))
    calib_rules = _build_calibration_grid(config)

    calib_nogate = evaluate_loader(model, calib_m85, device, eval_rounds, False, config['default_accept_rule'], config['precision'])
    best_rule, best_calib, clean_pass = calibrate_grid_fast(
        model, calib_m85, device, eval_rounds, calib_rules, config['precision'], clean_min_calib=clean_min_calib
    )
    audit_nogate = evaluate_loader(model, audit_m85, device, eval_rounds, False, best_rule, config['precision'])
    audit_gated = evaluate_loader(model, audit_m85, device, eval_rounds, True, best_rule, config['precision'])
    audit_tta4 = evaluate_tta4_r1_nogate(model, audit_m85, device, config['precision'])
    oracle_curve = evaluate_with_oracle_curve(model, audit_m85, device, eval_rounds, best_rule, config['precision'])
    ext_res = _eval_ext_datasets(model, multi_manifest, device, config, best_rule, args.functional_test, severities=('mild85',))
    latency = benchmark_latency_1024(model, device, config['precision'], warmup=5 if args.functional_test else 15, iters=10 if args.functional_test else 40)

    total_params = sum(p.numel() for p in model.parameters())
    # Branch D 物理辅助头仅训练用，额外记录推理纯参数量
    infer_params = (
        sum(p.numel() for n, p in model.named_parameters() if not n.startswith(('phys_offset_head.', 'phys_facade_head.')))
        if branch == 'd'
        else total_params
    )
    report = {
        'run_name': args.run_name,
        'branch': f'branch_{branch}',
        'input_mode': 'mild85',
        'clean_min_calib': clean_min_calib,
        'total_parameters': infer_params,
        'train_parameters': total_params,
        'latency_1024_bf16': latency,
        'clean_threshold_met_on_calib': clean_pass,
        'selected_rule': best_rule,
        'calibrate_1024_mild85_nogate': calib_nogate,
        'calibrate_1024_mild85_gated': best_calib,
        'audit_1024_mild85_nogate': audit_nogate,
        'audit_1024_mild85_gated': audit_gated,
        'audit_1024_mild85_r1_nogate_tta4': audit_tta4,
        'oracle_99_delivery_curve': oracle_curve,
        **ext_res,
    }
    macro_3ds = _compute_3ds_macro(report)
    if macro_3ds is not None:
        report['summary_3datasets'] = macro_3ds
    write_json(run_dir / 'final_report.json', report)
    print(f'=== Branch {branch.upper()} Audit & 99% Curve ===', json.dumps({
        'run_name': args.run_name,
        'params_m': round(infer_params / 1e6, 2),
        'gated': audit_gated['final_corrupted_macro_iou'],
        'clean': audit_gated['clean_iou'],
        'oracle_99': oracle_curve.get('min_review_pct_for_target_iou'),
    }, ensure_ascii=False), flush=True)


# =============================================================================
# Branch E: 训练专职 SparseROI2xRefiner + 跨分支正交融合 + 99% IoU 交付闭环
# =============================================================================

def _load_any_branch_model(run_dir: Path, device: torch.device):
    cfg = json.loads((run_dir / 'config_used.json').read_text(encoding='utf-8'))
    rep = json.loads((run_dir / 'final_report.json').read_text(encoding='utf-8'))
    ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=False)
    branch = rep.get('branch') or ckpt.get('branch') or 'r'
    mcfg = dict(cfg['model'])
    common = dict(
        backbone_mode=mcfg.get('backbone_mode', 'lite'),
        lite_depths=tuple(mcfg.get('lite_depths', [2, 2, 4, 2])),
        lite_mlp_ratio=float(mcfg.get('lite_mlp_ratio', 2.0)),
        neck_dim=int(mcfg.get('neck_dim', 64)),
        pretrained_file=None,
        vendor_dir=os.environ.get('VMAMBA_VENDOR_DIR'),
        use_local_branch=bool(mcfg.get('use_local_branch', True)),
        use_o1_birth=bool(mcfg.get('use_o1_birth', False)),
        o1_version=str(mcfg.get('o1_version', 'v2')),
        use_o2_center_fg=bool(mcfg.get('use_o2_center_fg', False)),
        use_o3_prototype=bool(mcfg.get('use_o3_prototype', False)),
        use_shift_warp=bool(mcfg.get('use_shift_warp', False)),
        use_dysample_s1=bool(mcfg.get('use_dysample_s1', False)),
        use_o4_geo_accept=bool(mcfg.get('use_o4_geo_accept', False)),
        logit_scale=float(mcfg.get('logit_scale', 8.0)),
        detach_accept_inputs=bool(mcfg.get('detach_accept_inputs', True)),
    )
    if branch == 'branch_a':
        model = BranchAInstPolyCorrector(**common)
        rounds = int(cfg.get('max_rounds_eval', 2))
    elif branch == 'branch_b':
        model = BranchBPromptSAMCorrector(**common)
        rounds = int(cfg.get('max_rounds_eval', 2))
    elif branch == 'branch_c':
        model = BranchCBridgeFlowCorrector(flow_steps=int(mcfg.get('flow_steps', 4)), **common)
        rounds = 1
    elif branch == 'branch_d':
        model = BranchDPhys3DDistillCorrector(**common)
        rounds = int(cfg.get('max_rounds_eval', 2))
    else:
        model = GLLightMambaCorrector(**common)
        rounds = int(cfg.get('max_rounds_eval', 2))
    model.load_state_dict(ckpt['model'], strict=False)
    model.to(device).eval()
    return model, rep.get('selected_rule', DEFAULT_ACCEPT_RULE), rounds, rep


def _run_branch_e(args, config: dict, settings: dict, partition: dict, run_dir: Path, device: torch.device, multi_manifest: dict | None) -> None:
    cand_dirs = [Path(p) for p in (args.ensemble_runs or '').split(',') if p and (Path(p) / 'best.pt').exists() and (Path(p) / 'final_report.json').exists()]
    if not cand_dirs:
        raise ValueError('Branch E 需要通过 --ensemble-runs 传入至少一个已完成的 R/A/B/C/D 运行目录')

    # 按审核/校准表现排序，挑出所有有效候选模型（保留至多 4 个正交分支）
    scored = []
    for d in cand_dirs:
        rep = json.loads((d / 'final_report.json').read_text(encoding='utf-8'))
        cal_g = rep.get('calibrate_1024_mild85_gated') or {}
        scored.append((float(cal_g.get('final_corrupted_macro_iou') or 0.0), d))
    scored.sort(key=lambda x: x[0], reverse=True)
    selected_dirs = [d for _, d in scored[:4]]
    print('>>> [Branch E] Selected orthogonal branches (ranked strictly by calib):', [d.name for d in selected_dirs], flush=True)

    # 1. 训练极轻专职 SparseROI2xRefiner (~1.1M 参数，以头号模型作为粗精修提供器，256->512 2x 专项训练)
    lead_model, lead_rule, lead_rounds, _ = _load_any_branch_model(selected_dirs[0], device)
    refiner = SparseROI2xRefiner(in_ch=6, base_ch=32).to(device)
    ref_ckpt = run_dir / 'sparse_roi_2x_refiner.pt'

    if not args.eval_only or not ref_ckpt.exists():
        roi_settings = dict(settings)
        roi_settings['patch_size'] = 256  # 256 原图 -> 2x 放大至 512 训练等效 1px 精修
        roi_settings['batch_per_gpu'] = 2 if args.functional_test else 8
        epochs = 1 if args.functional_test else int(config.get('roi_refiner_epochs', 10))
        opt = torch.optim.AdamW(refiner.parameters(), lr=3e-4, weight_decay=1e-2)
        amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()

        for ep in range(1, epochs + 1):
            t0 = time.time()
            bonai_roi_ds = DualTierRoofEpisodes(
                cache=args.cache,
                project_root=PROJECT_ROOT,
                split='train',
                settings=roi_settings,
                corrupt_severe_fn=corrupt_severe_fn,
                training=True,
                include_clean=False,
                clean_every=4,
                severity='mild85',
                excluded_groups=config['excluded_groups'],
                epoch=ep - 1,
                return_center_target=False,
            )
            roi_parts = [bonai_roi_ds]
            if multi_manifest is not None:
                for key, s_off in (('whu_train', 301), ('inria_train', 402)):
                    if multi_manifest.get(key):
                        roi_parts.append(
                            ImageMaskRoofEpisodes(
                                items=multi_manifest[key],
                                corrupt_severe_fn=corrupt_severe_fn,
                                seed=config['seed'] + s_off,
                                epoch=ep - 1,
                                training=True,
                                severity='mild85',
                                clean_ratio=0.25,
                                mild_ratio=0.75,
                                patch_size=256,
                                max_samples_per_epoch=2 if args.functional_test else 800,
                            )
                        )
            ds = ConcatDataset(roi_parts) if len(roi_parts) > 1 else bonai_roi_ds
            loader = _make_loader(ds, roi_settings['batch_per_gpu'], 0, shuffle=True)
            refiner.train()
            l_sum, n_b = 0.0, 0
            for batch in loader:
                rgb = torch.as_tensor(batch['rgb']).to(device)
                ini = torch.as_tensor(batch['initial']).to(device)
                ref = torch.as_tensor(batch['reference']).to(device)
                val = torch.as_tensor(batch['valid']).to(device)
                with torch.no_grad(), amp_ctx:
                    lead_out = run_lite_episode(lead_model, rgb, ini, rounds=lead_rounds, use_accept_gate=True, accept_rule=lead_rule)
                    coarse = lead_out['probability']
                    rgb_p = torch.sigmoid(lead_out['rgb_roof_logits'])
                up_sz = (512, 512)
                with amp_ctx:
                    pred_2x, logit_2x = refiner(
                        F.interpolate(rgb, size=up_sz, mode='bilinear', align_corners=False),
                        F.interpolate(coarse, size=up_sz, mode='bilinear', align_corners=False),
                        F.interpolate(ini, size=up_sz, mode='bilinear', align_corners=False),
                        F.interpolate(rgb_p, size=up_sz, mode='bilinear', align_corners=False),
                    )
                    ref_2x = (F.interpolate(ref, size=up_sz, mode='bilinear', align_corners=False) >= 0.5).float()
                    val_2x = (F.interpolate(val, size=up_sz, mode='bilinear', align_corners=False) > 0.5).float()
                    crs_2x = F.interpolate(coarse, size=up_sz, mode='bilinear', align_corners=False)
                    loss = proposal_correction_loss(
                        current=crs_2x, candidate=pred_2x, candidate_logit=logit_2x,
                        reference=ref_2x, valid=val_2x, error_focus_weight=3.0, clean_preserve_weight=0.6
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
                opt.step()
                l_sum += float(loss.detach().item())
                n_b += 1
            print(f'[branch_e SparseROI2xRefiner {ep}/{epochs}] loss={l_sum/max(n_b,1):.4f} ({time.time()-t0:.1f}s)', flush=True)
        atomic_checkpoint(ref_ckpt, {'model': refiner.state_dict()})
    else:
        refiner.load_state_dict(torch.load(ref_ckpt, map_location='cpu', weights_only=False)['model'])
    refiner.eval()

    # 2. 在独立 calib 1024 上选择最优集成权重 + 验证是否启用 SparseROI2xRefiner（绝不在 audit 上调权！）
    native_settings = dict(settings)
    native_settings.update(patch_size=config['native_eval_size'], batch_per_gpu=1 if args.functional_test else 2, validation_crops_per_image=1)
    calib_loader = _build_bonai_val_loader(args.cache, native_settings, partition['calibration_groups'], config['excluded_groups'], 'mild85')
    audit_loader = _build_bonai_val_loader(args.cache, native_settings, partition['audit_groups'], config['excluded_groups'], 'mild85')

    loaded = []
    for d in selected_dirs:
        m, r, rnds, _ = _load_any_branch_model(d, device)
        loaded.append((d.name, m, r, rnds))

    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()

    @torch.no_grad()
    def _eval_ensemble(loader, weights: list[float], use_roi2x: bool, use_tta: bool = False) -> tuple[dict, dict]:
        totals: dict[str, list[dict[str, int]]] = {}
        rgb_totals = _empty_counts()
        probs_curve, refs_curve, vals_curve = [], [], []
        flips = [
            (lambda x: x, lambda x: x),
            (lambda x: torch.flip(x, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
        ] if use_tta else [(lambda x: x, lambda x: x)]

        for batch in loader:
            batch = materialize_batch(batch)
            rgb = batch['rgb'].to(device)
            ini = batch['initial'].to(device)
            init_np = batch['initial'][:, 0].numpy() >= 0.5
            ref_np = batch['reference'][:, 0].numpy() >= 0.5
            val_np = batch['valid'][:, 0].numpy() > 0.5
            modes = batch['mode']

            ens_prob = torch.zeros_like(ini, dtype=torch.float32)
            ens_rgb = torch.zeros_like(ini, dtype=torch.float32)
            for (_, m, rule, rnds), w in zip(loaded, weights):
                if w <= 0:
                    continue
                p_acc = torch.zeros_like(ini, dtype=torch.float32)
                r_acc = torch.zeros_like(ini, dtype=torch.float32)
                for fwd, inv in flips:
                    with amp_ctx:
                        res = run_lite_episode(m, fwd(rgb), fwd(ini), rounds=rnds, use_accept_gate=True, accept_rule=rule)
                        p_acc += inv(res['probability'].float())
                        r_acc += inv(torch.sigmoid(res['rgb_roof_logits'].float()))
                ens_prob += w * (p_acc / len(flips))
                ens_rgb += w * (r_acc / len(flips))

            if use_roi2x:
                with amp_ctx:
                    ens_prob = apply_sparse_roi_2x_refinement(
                        refiner, rgb, ens_prob.to(rgb.dtype), ini, ens_rgb.to(rgb.dtype), top_k=6, roi_hw=128
                    ).float()

            pred_np = ens_prob[:, 0].cpu().numpy()
            rgb_b = ens_rgb[:, 0].cpu().numpy() >= 0.5
            for i, mode in enumerate(modes):
                slot = totals.setdefault(mode, [_empty_counts(), _empty_counts(), _empty_counts()])
                _add_counts(slot[0], counts(init_np[i], init_np[i], ref_np[i], val_np[i]))
                _add_counts(slot[1], counts(init_np[i], pred_np[i] >= 0.5, ref_np[i], val_np[i]))
                _add_counts(slot[2], counts(init_np[i], pred_np[i] >= 0.5, ref_np[i], val_np[i]))
                _add_counts(rgb_totals, counts(init_np[i], rgb_b[i], ref_np[i], val_np[i]))
                if mode != 'clean':
                    probs_curve.append(pred_np[i])
                    refs_curve.append(ref_np[i])
                    vals_curve.append(val_np[i])

        summary = _summarize_totals(totals, rgb_totals)
        curve = compute_oracle_review_curve(probs_curve, refs_curve, vals_curve, tile_size=128)
        return summary, curve

    n_m = len(loaded)
    w_lead = [1.0] + [0.0] * (n_m - 1)
    w_eq = [1.0 / n_m] * n_m
    w_top2 = ([0.6, 0.4] + [0.0] * (n_m - 2)) if n_m >= 2 else w_lead

    # 在 calib 上对比 lead+roi2x、均匀多分支集成、Top2 加权集成
    candidates_cfg = [
        ('lead_plus_roi2x', w_lead, True),
        ('ens_equal_no_roi', w_eq, False),
        ('ens_equal_plus_roi2x', w_eq, True),
        ('ens_top2_plus_roi2x', w_top2, True),
    ]
    best_tag, best_w, best_roi, best_cal_iou = candidates_cfg[0][0], w_lead, True, -1.0
    calib_table = {}
    for tag, ws, use_r in candidates_cfg:
        cal_res, _ = _eval_ensemble(calib_loader, ws, use_r, use_tta=False)
        calib_table[tag] = {'corrupted': cal_res['final_corrupted_macro_iou'], 'clean': cal_res['clean_iou']}
        if cal_res['clean_iou'] >= 0.98 and cal_res['final_corrupted_macro_iou'] > best_cal_iou:
            best_cal_iou = cal_res['final_corrupted_macro_iou']
            best_tag, best_w, best_roi = tag, ws, use_r

    # 在独立审核集 audit 1024 上评测 + 可选 WHU 512 / Inria 1024 三库集成评测
    audit_lead_roi, curve_lead = _eval_ensemble(audit_loader, w_lead, True, use_tta=False)
    audit_best, curve_best = _eval_ensemble(audit_loader, best_w, best_roi, use_tta=False)
    audit_best_tta, curve_best_tta = _eval_ensemble(audit_loader, best_w, best_roi, use_tta=True)

    ext_ens = {}
    if multi_manifest is not None:
        for ds_name, key in (('whu_512', 'whu_val'), ('inria_1024', 'inria_val')):
            if not multi_manifest.get(key):
                continue
            items = multi_manifest[key][:2] if args.functional_test else multi_manifest[key]
            ext_ds = ImageMaskRoofEpisodes(
                items=items,
                corrupt_severe_fn=corrupt_severe_fn,
                seed=config['seed'] + (301 if ds_name.startswith('whu') else 401),
                training=False,
                severity='mild85',
                include_clean=True,
            )
            ext_loader = _make_loader(ext_ds, batch_size=1 if args.functional_test else (4 if ds_name.startswith('whu') else 2), workers=0, shuffle=False)
            ext_res_ds, ext_curve_ds = _eval_ensemble(ext_loader, best_w, best_roi, use_tta=False)
            ext_ens[f'audit_{ds_name}_mild85_gated'] = ext_res_ds
            ext_ens[f'oracle_99_{ds_name}'] = ext_curve_ds

    report = {
        'run_name': args.run_name,
        'branch': 'branch_e',
        'input_mode': 'mild85',
        'ensemble_members': [name for name, _, _, _ in loaded],
        'refiner_parameters': sum(p.numel() for p in refiner.parameters()),
        'total_parameters': sum(p.numel() for p in refiner.parameters()) + sum(p.numel() for p in loaded[0][1].parameters()),
        'calib_selection_table': calib_table,
        'selected_strategy': {'tag': best_tag, 'weights': best_w, 'use_roi2x': best_roi},
        'audit_lead_plus_roi2x': audit_lead_roi,
        'audit_1024_mild85_gated': audit_best,
        'audit_1024_mild85_nogate': audit_best,
        'audit_1024_mild85_r1_nogate_tta4': audit_best_tta,
        'oracle_99_delivery_curve_lead_roi': curve_lead,
        'oracle_99_delivery_curve': curve_best,
        'oracle_99_delivery_curve_tta': curve_best_tta,
        **ext_ens,
    }
    macro_3ds = _compute_3ds_macro(report)
    if macro_3ds is not None:
        report['summary_3datasets'] = macro_3ds
    write_json(run_dir / 'final_report.json', report)
    print('=== Branch E Triage+ROI2x+Ensemble & 99% Curve ===', json.dumps({
        'strategy': best_tag,
        'lead_plus_roi2x': audit_lead_roi['final_corrupted_macro_iou'],
        'best_gated': audit_best['final_corrupted_macro_iou'],
        'best_tta': audit_best_tta['final_corrupted_macro_iou'],
        'clean': audit_best['clean_iou'],
        'oracle_99': curve_best_tta.get('min_review_pct_for_target_iou'),
    }, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', choices=('a', 'b', 'c', 'd', 'e'), required=True)
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--pretrained-file', default=None)
    parser.add_argument('--multi-data-manifest', default=None)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--sam-repo', default=None)
    parser.add_argument('--sam-checkpoint', default=None)
    parser.add_argument('--phys3d-dir', default=None)
    parser.add_argument('--teacher-dir', default=None)
    parser.add_argument('--ensemble-runs', default=None)
    parser.add_argument('--functional-test', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    work = configure_runtime(args.work_root)
    seed_everything(config['seed'])

    settings = {
        'patch_size': config['patch_size'],
        'rounds': config['rounds'],
        'batch_per_gpu': config['batch_per_gpu'],
        'gradient_accumulation': config['gradient_accumulation'],
        'workers_per_gpu': config['workers_per_gpu'],
        'precision': config['precision'],
        'train_crops_per_image': config.get('train_crops_per_image', 2),
        'validation_crops_per_image': 1,
        'seed': config['seed'],
        'validation_seed': config['seed'] + 777,
        'calibration_fraction': 0.5,
        'calibration_seed': 20261104,
        'release_current_below': 0.5,
        'release_candidate_threshold': 0.85,
    }
    _, partition = prepare_partition(args.cache, settings, functional_only=args.functional_test, verify=False)
    run_dir = work / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / 'config_used.json', config)
    write_json(run_dir / 'partition.json', partition)

    multi_manifest = (
        json.loads(Path(args.multi_data_manifest).read_text(encoding='utf-8'))
        if args.multi_data_manifest and Path(args.multi_data_manifest).exists()
        else None
    )

    if args.branch == 'e':
        _run_branch_e(args, config, settings, partition, run_dir, device, multi_manifest)
        return

    mcfg = config['model']
    common = dict(
        backbone_mode=mcfg.get('backbone_mode', 'lite'),
        lite_depths=tuple(mcfg.get('lite_depths', [2, 2, 4, 2])),
        lite_mlp_ratio=float(mcfg.get('lite_mlp_ratio', 2.0)),
        neck_dim=int(mcfg.get('neck_dim', 64)),
        pretrained_file=args.pretrained_file or mcfg.get('pretrained_file'),
        vendor_dir=os.environ.get('VMAMBA_VENDOR_DIR') or mcfg.get('vendor_dir'),
        use_local_branch=bool(mcfg.get('use_local_branch', True)),
        use_o1_birth=bool(mcfg.get('use_o1_birth', False)),
        o1_version=str(mcfg.get('o1_version', 'v2')),
        use_o2_center_fg=bool(mcfg.get('use_o2_center_fg', False)),
        use_o3_prototype=bool(mcfg.get('use_o3_prototype', True)),
        use_shift_warp=bool(mcfg.get('use_shift_warp', False)),
        use_dysample_s1=bool(mcfg.get('use_dysample_s1', False)),
        use_o4_geo_accept=bool(mcfg.get('use_o4_geo_accept', True)),
        logit_scale=float(mcfg.get('logit_scale', 8.0)),
        detach_accept_inputs=bool(mcfg.get('detach_accept_inputs', True)),
    )
    if args.branch == 'a':
        model = BranchAInstPolyCorrector(**common).to(device)
    elif args.branch == 'b':
        model = BranchBPromptSAMCorrector(**common).to(device)
    elif args.branch == 'c':
        model = BranchCBridgeFlowCorrector(flow_steps=int(mcfg.get('flow_steps', 4)), **common).to(device)
    else:
        model = BranchDPhys3DDistillCorrector(**common).to(device)

    print(f'=== Branch {args.branch.upper()} ({args.run_name}) initialized: {sum(p.numel() for p in model.parameters())/1e6:.3f}M params ===', flush=True)
    _train_branch_abcd(args.branch, model, args, config, settings, partition, run_dir, device, multi_manifest)


if __name__ == '__main__':
    main()
