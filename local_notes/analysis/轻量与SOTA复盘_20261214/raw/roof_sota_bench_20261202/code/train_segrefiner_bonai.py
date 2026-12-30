"""SegRefiner (官方 DenoiseUNet 离散扩散去噪) BONAI 同口径端到端训练与 1024 锁定审核脚本。"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load_official_denoise_unet(segrefiner_repo: str):
    """直接加载 SegRefiner 官方 diffusion_unet_head.py 中的 DenoiseUNet，无需 mmcv 依赖。"""
    # 注入最小 mmcv/builder 桩，仅用于让官方文件无改源码直接导入
    mmcv_mod = types.ModuleType('mmcv')
    mmcv_runner = types.ModuleType('mmcv.runner')
    mmcv_runner.BaseModule = nn.Module
    sys.modules['mmcv'] = mmcv_mod
    sys.modules['mmcv.runner'] = mmcv_runner

    class _DummyReg:
        def register_module(self, *a, **kw):
            def _dec(cls):
                return cls
            return _dec

    pkg = types.ModuleType('sr_pkg')
    pkg.__path__ = [str(Path(segrefiner_repo) / 'mmdet' / 'models')]
    builder_mod = types.ModuleType('sr_pkg.builder')
    builder_mod.HEADS = _DummyReg()
    dh_pkg = types.ModuleType('sr_pkg.dense_heads')
    dh_pkg.__path__ = [str(Path(segrefiner_repo) / 'mmdet' / 'models' / 'dense_heads')]
    sys.modules['sr_pkg'] = pkg
    sys.modules['sr_pkg.builder'] = builder_mod
    sys.modules['sr_pkg.dense_heads'] = dh_pkg

    src = Path(segrefiner_repo) / 'mmdet' / 'models' / 'dense_heads' / 'diffusion_unet_head.py'
    spec = importlib.util.spec_from_file_location('sr_pkg.dense_heads.diffusion_unet_head', src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['sr_pkg.dense_heads.diffusion_unet_head'] = mod
    spec.loader.exec_module(mod)
    return mod.DenoiseUNet


class OfficialSegRefinerModel(nn.Module):
    """封装 SegRefiner 官方 DenoiseUNet 与 6 步条件离散扩散前向/反向过程。"""

    def __init__(self, segrefiner_repo: str, model_channels: int = 96, num_timesteps: int = 6):
        super().__init__()
        DenoiseUNet = load_official_denoise_unet(segrefiner_repo)
        self.denoise_model = DenoiseUNet(
            in_channels=4,
            out_channels=1,
            model_channels=model_channels,
            num_res_blocks=2,
            num_heads=4,
            num_heads_upsample=-1,
            attention_strides=(16, 32),
            learn_time_embd=True,
            channel_mult=(1, 1, 2, 2, 4, 4),
            dropout=0.0,
        )
        self.num_timesteps = num_timesteps
        betas_cumprod = np.linspace(0.8, 0.0, num_timesteps, dtype=np.float32)
        self.register_buffer('betas_cumprod', torch.from_numpy(betas_cumprod))
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def q_sample(self, x_start: torch.Tensor, x_last: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        probs = self.betas_cumprod[t].view(-1, 1, 1, 1)
        noise = torch.rand_like(x_start)
        trans = (noise < probs).to(x_start.dtype)
        return trans * x_start + (1.0 - trans) * x_last

    def forward_train(self, rgb: torch.Tensor, coarse: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        norm_rgb = (rgb - self.rgb_mean) / self.rgb_std
        t = torch.randint(0, self.num_timesteps, (len(rgb),), device=rgb.device)
        x_t = self.q_sample(target, coarse, t)
        logits = self.denoise_model(torch.cat([norm_rgb, x_t], dim=1), t)

        mask = (valid > 0.5).float()
        bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
        loss_bce = (bce * mask).sum() / mask.sum().clamp_min(1.0)

        # SegRefiner 官方 TextureL1Loss：Sobel 梯度 L1 损失（权重 5.0）
        prob = torch.sigmoid(logits.float())
        dy_p = (prob[:, :, 1:, :] - prob[:, :, :-1, :])
        dy_t = (target.float()[:, :, 1:, :] - target.float()[:, :, :-1, :])
        dx_p = (prob[:, :, :, 1:] - prob[:, :, :, :-1])
        dx_t = (target.float()[:, :, :, 1:] - target.float()[:, :, :, :-1])
        vy = mask[:, :, 1:, :]
        vx = mask[:, :, :, 1:]
        loss_tex = 0.5 * (
            ((dy_p - dy_t).abs() * vy).sum() / vy.sum().clamp_min(1.0)
            + ((dx_p - dx_t).abs() * vx).sum() / vx.sum().clamp_min(1.0)
        )
        return loss_bce + 5.0 * loss_tex

    @torch.no_grad()
    def sample_denoise(self, rgb: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        """6 步条件离散扩散反向去噪（从 t=T-1 到 t=0）。"""
        norm_rgb = (rgb - self.rgb_mean) / self.rgb_std
        x_t = coarse.clone()
        b = len(rgb)
        for step in range(self.num_timesteps - 1, -1, -1):
            t = torch.full((b,), step, device=rgb.device, dtype=torch.long)
            logits = self.denoise_model(torch.cat([norm_rgb, x_t], dim=1), t)
            pred_x0 = torch.sigmoid(logits.float()).to(coarse.dtype)
            if step > 0:
                alpha_prev = float(self.betas_cumprod[step - 1].item())
                x_t = alpha_prev * pred_x0 + (1.0 - alpha_prev) * coarse
            else:
                x_t = pred_x0
        return x_t


@torch.no_grad()
def evaluate_segrefiner(model: OfficialSegRefinerModel, loader, device, counts_fn, summarize_fn, empty_fn, add_fn, fast_mode: bool = False):
    model.eval()
    totals = {}
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    for batch in loader:
        from legacy import materialize_batch
        batch = materialize_batch(batch)
        rgb = batch['rgb'].to(device)
        initial = batch['initial'].to(device)
        reference = batch['reference']
        valid = batch['valid']
        modes = batch['mode']

        with amp:
            # 1024 显存安全：若原图 1024 则以 512 滑窗/全图推理（先试全图，attention_strides=(16,32) 在 512 下最稳，1024 下用 4 块 512 拼接或直接全图）
            h, w = rgb.shape[-2:]
            if h <= 512 and w <= 512:
                prob = model.sample_denoise(rgb, initial)
            else:
                # 1024 图切 4 块 512x512 无缝拼接（与 SegRefiner 官方局部/全局 512 尺度对齐，避免 1024 自注意力 OOM）
                prob = torch.zeros_like(initial)
                for y0 in (0, h - 512):
                    for x0 in (0, w - 512):
                        prob[:, :, y0 : y0 + 512, x0 : x0 + 512] = model.sample_denoise(
                            rgb[:, :, y0 : y0 + 512, x0 : x0 + 512],
                            initial[:, :, y0 : y0 + 512, x0 : x0 + 512],
                        )

        if fast_mode:
            pred_h = (prob[:, 0] >= 0.5)
            ref_h = (reference[:, 0].to(device) >= 0.5)
            val_h = (valid[:, 0].to(device) > 0.5)
            for i, mode in enumerate(modes):
                slot = totals.setdefault(mode, empty_fn())
                v, p, r = val_h[i], pred_h[i], ref_h[i]
                slot['tp'] += int((p & r & v).sum().item())
                slot['fp'] += int((p & ~r & v).sum().item())
                slot['fn'] += int((~p & r & v).sum().item())
            continue

        init_np_b = (batch['initial'][:, 0].numpy() >= 0.5)
        pred_np_b = (prob[:, 0].detach().cpu().float().numpy() >= 0.5)
        ref_np_b = (reference[:, 0].numpy() >= 0.5)
        val_np_b = (valid[:, 0].numpy() > 0.5)
        for i, mode in enumerate(modes):
            slot = totals.setdefault(mode, empty_fn())
            add_fn(slot, counts_fn(init_np_b[i], pred_np_b[i], ref_np_b[i], val_np_b[i]))

    by_mode = {}
    corr_iou, corr_bf1 = [], []
    tot_rep = tot_dmg = tot_chg = 0
    for mode, cf in sorted(totals.items()):
        sf = summarize_fn(cf)
        ifn = float(sf['roof_iou'] or 0.0)
        bf1 = float(sf['boundary_f1_2px'] or 0.0)
        rep, dmg, chg = int(cf['repaired']), int(cf['damaged']), int(cf['changed'])
        by_mode[mode] = {
            'final_iou': round(ifn, 6),
            'boundary_f1_2px': round(bf1, 6),
            'repaired_pixels': rep,
            'damaged_pixels': dmg,
            'net_errors_removed': rep - dmg,
            'edit_precision': round(rep / chg, 6) if chg > 0 else 1.0,
        }
        if mode != 'clean':
            corr_iou.append(ifn)
            corr_bf1.append(bf1)
            tot_rep += rep
            tot_dmg += dmg
            tot_chg += chg
    clean_iou = by_mode.get('clean', {}).get('final_iou', 0.0)
    corr_macro = sum(corr_iou) / len(corr_iou) if corr_iou else 0.0
    return {
        'final_corrupted_macro_iou': round(corr_macro, 6),
        'final_corrupted_boundary_f1_2px': round(sum(corr_bf1) / len(corr_bf1), 6) if corr_bf1 else 0.0,
        'clean_iou': round(clean_iou, 6),
        'selection_score': round(0.5 * corr_macro + 0.5 * clean_iou, 6),
        'corrupted_net_errors_removed': tot_rep - tot_dmg,
        'corrupted_edit_precision': round(tot_rep / tot_chg, 6) if tot_chg > 0 else 1.0,
        'by_mode': by_mode,
    }


def main():
    parser = argparse.ArgumentParser(description='SegRefiner 官方扩散网络 BONAI 同口径训练与 1024 审核')
    parser.add_argument('--segrefiner-repo', required=True)
    parser.add_argument('--code-dir', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--work-root', required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--model-channels', type=int, default=96)
    parser.add_argument('--functional-test', action='store_true')
    args = parser.parse_args()

    code_dir = Path(args.code_dir)
    for p in (str(code_dir), str(code_dir / 'region_guard')):
        if p not in sys.path:
            sys.path.insert(0, p)

    from unified_correction.train import CleanMixedEpisodes, build_val_loader, _empty_counts, _add_counts
    from legacy import (
        atomic_checkpoint,
        configure_runtime,
        counts,
        make_loader,
        materialize_batch,
        seed_everything,
        summarize,
        write_json,
    )
    from guard_runtime import prepare_partition

    work = configure_runtime(args.work_root)
    device = torch.device('cuda', 0)
    seed_everything(20261202)

    settings = {
        'patch_size': 512,
        'rounds': 1,
        'batch_per_gpu': 2,
        'gradient_accumulation': 8,
        'workers_per_gpu': 0 if args.functional_test else 4,
        'precision': 'bfloat16',
        'train_crops_per_image': 1 if args.functional_test else 2,
        'validation_crops_per_image': 1,
        'seed': 20261202,
        'validation_seed': 20261202 + 777,
        'calibration_fraction': 0.5,
        'calibration_seed': 20261104,
        'release_current_below': 0.5,
        'release_candidate_threshold': 0.85,
    }
    excluded = ['L18_107040_219552']
    _, partition = prepare_partition(args.cache, settings, functional_only=args.functional_test, verify=False)
    run_dir = work / 'runs' / 'sota_segrefiner_diffusion'
    run_dir.mkdir(parents=True, exist_ok=True)

    model = OfficialSegRefinerModel(args.segrefiner_repo, model_channels=args.model_channels, num_timesteps=6).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'[SegRefiner] Official DenoiseUNet params={total_params:,}', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sample_ds = CleanMixedEpisodes(args.cache, settings, 0, excluded, 4)
    batches = len(make_loader(sample_ds, settings, True, False))
    accum = settings['gradient_accumulation']
    total_steps = max(args.epochs * math.ceil(batches / accum), 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(s / total_steps, 1.0)))
    )
    calib_loader = build_val_loader(args.cache, settings, partition['calibration_groups'], excluded)
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16)

    best_score = -1.0
    no_improve = 0
    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        ds = CleanMixedEpisodes(args.cache, settings, ep, excluded, 4)
        loader = make_loader(ds, settings, True, False)
        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        steps = 0
        for step_idx, batch in enumerate(loader):
            batch = materialize_batch(batch, pin_memory=True)
            rgb = batch['rgb'].to(device, non_blocking=True)
            initial = batch['initial'].to(device, non_blocking=True)
            reference = batch['reference'].to(device, non_blocking=True)
            valid = batch['valid'].to(device, non_blocking=True)
            with amp:
                loss = model.forward_train(rgb, initial, reference, valid) / accum
            loss.backward()
            loss_acc += float(loss.item() * accum)
            steps += 1
            if ((step_idx + 1) % accum == 0) or (step_idx + 1 == len(loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_m = evaluate_segrefiner(model, calib_loader, device, counts, summarize, _empty_counts, _add_counts, fast_mode=True)
        avg_loss = loss_acc / max(steps, 1)
        elapsed = time.time() - t0
        rec = {'epoch': ep + 1, 'train_loss': round(avg_loss, 5), 'elapsed_sec': round(elapsed, 2), **val_m}
        with (run_dir / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(
            f"[SegRefiner {ep+1}/{args.epochs}] loss={avg_loss:.4f} "
            f"corr={val_m['final_corrupted_macro_iou']:.4f} clean={val_m['clean_iou']:.4f} "
            f"score={val_m['selection_score']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )
        state = {'epoch': ep + 1, 'model': model.state_dict(), 'val_metrics': val_m}
        atomic_checkpoint(run_dir / 'last.pt', state)
        if val_m['selection_score'] > best_score + 1e-4 or best_score < 0:
            best_score = val_m['selection_score']
            no_improve = 0
            atomic_checkpoint(run_dir / 'best.pt', state)
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f'[SegRefiner] 触发早停：连续 {no_improve} 轮无提升 (best_score={best_score:.4f})', flush=True)
                break

    # 加载最佳权重执行 1024 原图锁定审核
    ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'], strict=True)
    native_settings = dict(settings)
    native_settings.update(patch_size=1024, batch_per_gpu=1, validation_crops_per_image=1)
    audit_native = build_val_loader(args.cache, native_settings, partition['audit_groups'], excluded)
    audit_res = evaluate_segrefiner(model, audit_native, device, counts, summarize, _empty_counts, _add_counts, fast_mode=False)
    report = {
        'model': f'SegRefiner (Official DenoiseUNet, ch={args.model_channels}, T=6)',
        'total_parameters': total_params,
        'best_epoch': ckpt['epoch'],
        'audit_1024': audit_res,
    }
    write_json(run_dir / 'final_report.json', report)
    print('=== SegRefiner 1024 Audit Result ===', json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
