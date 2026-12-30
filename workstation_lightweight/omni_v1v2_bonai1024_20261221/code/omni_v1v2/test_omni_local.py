"""M1 & M2 全面本地单元测试（严格 < 20.0M、D4 矢量旋转精确数学等价、两阶段反传、非 32 倍数形状、无 NaN）。"""
from __future__ import annotations

from pathlib import Path
import sys

import torch

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS))
sys.path.insert(0, str(_THIS.parent))
sys.path.insert(0, str(_THIS.parent / 'early_cascade_x'))

from early_cascade_x.models_x import warp_with_pixel_flow
from models_omni import build_omni_model
from train_omni import compute_omni_step_loss, rotate_vector_field_ccw


def test_d4_vector_rotation_exact() -> None:
    """严格证明 rotate_vector_field_ccw 与图像 torch.rot90 + warp_with_pixel_flow 100% 符号等价！"""
    H = W = 64
    gt = torch.zeros(1, 1, H, W)
    gt[:, :, 20:36, 24:44] = 1.0
    dx, dy = 7, -5  # shifted prior at (x+dx, y+dy)
    prior = torch.zeros_like(gt)
    prior[:, :, 20 + dy : 36 + dy, 24 + dx : 44 + dx] = 1.0
    # 复位向量 = (-dx, -dy)
    flow = torch.zeros(1, 2, H, W)
    flow[:, 0] = float(-dx)
    flow[:, 1] = float(-dy)

    rec0 = warp_with_pixel_flow(prior, flow)
    assert float((rec0 - gt).abs().max().item()) < 1e-4, 'Base sign mismatch!'

    for k in (1, 2, 3):
        pri_r = torch.rot90(prior, k=k, dims=(-2, -1))
        gt_r = torch.rot90(gt, k=k, dims=(-2, -1))
        fl_r = rotate_vector_field_ccw(flow, k)
        rec_r = warp_with_pixel_flow(pri_r, fl_r)
        err = float((rec_r - gt_r).abs().max().item())
        assert err < 1e-4, f'D4 rotation k={k} sign mismatch! max_err={err}'
    print('[PASS] D4 90/180/270 vector field rotation exact sign equivalence (<1e-4)!')


def main() -> None:
    torch.manual_seed(0)
    test_d4_vector_rotation_exact()

    for variant in ('m1', 'm2'):
        m = build_omni_model(variant)
        n_params = m.count_infer_params()
        assert n_params < 20_000_000, f'{variant} exceeds 20M: {n_params}'
        print(f'>>> Testing {variant}: params={n_params/1e6:.2f}M (<20M OK) | {m.backbone_info}')
        for name, mod in m.named_children():
            print(f'    {name:18s}: {sum(p.numel() for p in mod.parameters())/1e6:.3f}M')

        m.train()
        rgb = torch.rand(2, 3, 128, 128)
        pri = (torch.rand(2, 1, 128, 128) > 0.65).float()
        tgt = (torch.rand(2, 1, 128, 128) > 0.60).float()
        val = torch.ones(2, 1, 128, 128)
        off = torch.randn(2, 2, 32, 32)
        fac = (torch.rand(2, 1, 32, 32) > 0.7).float()
        hp = torch.tensor([1.0, 1.0])
        sh_tgt = torch.randn(2, 2, 32, 32) * 8.0
        sh_act = torch.zeros(2, 1, 32, 32)
        sh_act[0, :, 8:20, 8:20] = 1.0  # batch 0 has shift, batch 1 is non-shift (tests both branches!)
        sh_w = (torch.rand(2, 1, 32, 32) > 0.5).float()

        o1, ctx = m.forward_step1(rgb, pri, return_3d=True)
        l1 = compute_omni_step_loss(o1, pri, tgt, val, off, fac, hp, sh_tgt, sh_act, sh_w, is_step1=True)
        assert torch.isfinite(l1), f'{variant} step1 non-finite: {l1}'
        (0.45 * l1).backward()

        o1_det = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in o1.items() if k in ('l8', 'l4', 'l1', 'prior_warped', 'disc_logits_full', 'hw')}
        o2 = m.forward_step2(ctx, o1_det, return_3d=False)
        l2 = compute_omni_step_loss(o2, pri, tgt, val, off, fac, hp, sh_tgt, sh_act, sh_w, is_step1=False)
        assert torch.isfinite(l2), f'{variant} step2 non-finite: {l2}'
        l2.backward()

        grads = [p.grad.abs().max().item() for p in m.parameters() if p.grad is not None]
        assert len(grads) > 100 and all(torch.isfinite(torch.tensor(g)) for g in grads), f'{variant} grad check failed'

        m.eval()
        for h, w in ((130, 142), (256, 256)):
            p1, p2, pa, wp = m.predict_prob(torch.rand(1, 3, h, w), (torch.rand(1, 1, h, w) > 0.5).float())
            for t_out in (p1, p2, pa, wp):
                assert tuple(t_out.shape) == (1, 1, h, w), f'{variant} shape mismatch: {t_out.shape}'
                assert torch.isfinite(t_out).all(), f'{variant} non-finite infer output'
        print(f'  [PASS] {variant}: loss1={l1.item():.4f} loss2={l2.item():.4f} grads_ok={len(grads)}')

    print('ALL M1 & M2 LOCAL UNIT TESTS PASSED!')


if __name__ == '__main__':
    main()
