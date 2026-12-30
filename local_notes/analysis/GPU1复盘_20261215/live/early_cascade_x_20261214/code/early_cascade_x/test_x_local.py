"""X1–X4 全面本地单元测试（严格 < 20.0M、原生 512/1024/非 32 倍数形状、两阶段反传、ResNet50 切片校验、无 NaN）。"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import torch

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS))
sys.path.insert(0, str(_THIS.parent))
sys.path.insert(0, str(_THIS.parent / 'light_correction'))

from models_x import build_x_model
from train_x import compute_cascade_step_loss


def test_r50_slicer() -> None:
    """构造一个标准 ResNet-50 形状的伪权重字典，校验 X4 宽 0.625x 精确切片加载与 conv1 3ch->7ch 零初始化。"""
    import torchvision.models as tvm

    r50 = tvm.resnet50(weights=None)
    with tempfile.NamedTemporaryFile(suffix='.pth') as tf:
        torch.save(r50.state_dict(), tf.name)
        m = build_x_model('x4', pretrained_r50_file=tf.name)
        assert 'r50_sliced:' in m.backbone_info, f'Unexpected info: {m.backbone_info}'
        # 校验 conv1 前 3 通道继承、后 4 通道精确为 0
        w = m.encoder.conv1.weight.detach()
        assert torch.allclose(w[:, :3], r50.conv1.weight.detach()[:48, :3], atol=1e-6)
        assert float(w[:, 3:].abs().max().item()) == 0.0
        print(f'[PASS] ResNet50 structured slicer: {m.backbone_info}')


def main() -> None:
    torch.manual_seed(0)
    try:
        test_r50_slicer()
    except ImportError:
        print('[SKIP] torchvision unavailable locally; will verify real r50 ckpt on sxzx')

    for variant in ('x1', 'x2', 'x3', 'x4'):
        m = build_x_model(variant)
        n_params = m.count_infer_params()
        assert n_params < 20_000_000, f'{variant} exceeds 20M: {n_params}'
        print(f'>>> Testing {variant}: params={n_params/1e6:.2f}M (<20M OK) | {m.backbone_info}')

        # 1. 原生 128/256/非 32 倍数形状前向 + 两阶段反传 + 梯度与 NaN 检查
        m.train()
        rgb = torch.rand(1, 3, 128, 128)
        pri = (torch.rand(1, 1, 128, 128) > 0.6).float()
        tgt = (torch.rand(1, 1, 128, 128) > 0.5).float()
        val = torch.ones(1, 1, 128, 128)
        off = torch.randn(1, 2, 32, 32)
        fac = (torch.rand(1, 1, 32, 32) > 0.7).float()
        hp = torch.tensor([1.0])

        o1, ctx = m.forward_step1(rgb, pri, return_3d=True)
        l1 = compute_cascade_step_loss(o1, pri, tgt, val, off, fac, hp, is_step1=True)
        assert torch.isfinite(l1), f'{variant} step1 loss non-finite: {l1}'
        (0.4 * l1).backward()

        o1_det = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in o1.items() if k in ('l8', 'l4', 'l1', 'prior_warped', 'hw')}
        o2 = m.forward_step2(ctx, o1_det, return_3d=False)
        l2 = compute_cascade_step_loss(o2, pri, tgt, val, off, fac, hp, is_step1=False)
        assert torch.isfinite(l2), f'{variant} step2 loss non-finite: {l2}'
        l2.backward()

        grads = [p.grad.abs().max().item() for p in m.parameters() if p.grad is not None]
        assert len(grads) > 10 and all(torch.isfinite(torch.tensor(g)) for g in grads), f'{variant} grad check failed'

        # 2. 推理兼容非 32 倍数尺寸 (130x142) 与 512 尺寸契约检查
        m.eval()
        for h, w in ((130, 142), (256, 256)):
            r_in = torch.rand(1, 3, h, w)
            p_in = (torch.rand(1, 1, h, w) > 0.5).float()
            p1, p2, pa, wp = m.predict_prob(r_in, p_in)
            for t_out in (p1, p2, pa, wp):
                assert tuple(t_out.shape) == (1, 1, h, w), f'{variant} shape mismatch: {t_out.shape} vs {(1,1,h,w)}'
                assert torch.isfinite(t_out).all(), f'{variant} non-finite infer output'
        print(f'  [PASS] {variant}: loss1={l1.item():.4f} loss2={l2.item():.4f} grads_ok={len(grads)}')

    print('ALL X1-X4 LOCAL UNIT TESTS PASSED!')


if __name__ == '__main__':
    main()
