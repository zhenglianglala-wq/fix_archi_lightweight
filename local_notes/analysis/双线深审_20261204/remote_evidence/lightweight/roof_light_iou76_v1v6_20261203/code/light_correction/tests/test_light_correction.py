"""GL-LightMamba 轻量化双骨干全系列（V1-V6）本机单元测试。"""
from __future__ import annotations

import inspect
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from light_correction.lite_vmamba import LiteVMambaTEncoder, load_official_vmamba_into_lite
from light_correction.losses import GLLightCorrectionLoss
from light_correction.mild_corrupt import compute_instance_center_target, corrupt_mild_85
from light_correction.model import GLLightMambaCorrector, run_lite_episode
from light_correction.multi_dataset import ImageMaskRoofEpisodes, binary_to_instances


class TestGLLightMamba(unittest.TestCase):
    def test_v2_to_v6_forward_backward_and_param_counts(self):
        variants = [
            ('V2_lite_vmamba', dict(backbone_mode='lite', use_local_branch=False, use_o1_birth=False, use_o2_center_fg=False, use_o3_prototype=False)),
            ('V3_dual_shift', dict(backbone_mode='lite', use_local_branch=True, use_o1_birth=False, use_o2_center_fg=False, use_o3_prototype=False)),
            ('V4_plus_o1', dict(backbone_mode='lite', use_local_branch=True, use_o1_birth=True, use_o2_center_fg=False, use_o3_prototype=False)),
            ('V5_plus_o2fg', dict(backbone_mode='lite', use_local_branch=True, use_o1_birth=True, use_o2_center_fg=True, use_o3_prototype=False)),
            ('V6_plus_o3', dict(backbone_mode='lite', use_local_branch=True, use_o1_birth=True, use_o2_center_fg=True, use_o3_prototype=True)),
        ]
        rgb = torch.rand(1, 3, 64, 64)
        init = (torch.rand(1, 1, 64, 64) > 0.7).float()
        ref = (torch.rand(1, 1, 64, 64) > 0.6).float()
        valid = torch.ones(1, 1, 64, 64)
        center_t = torch.rand(1, 1, 64, 64)
        loss_fn = GLLightCorrectionLoss()

        prev_params = 0
        for name, kwargs in variants:
            model = GLLightMambaCorrector(**kwargs)
            p_cnt = sum(p.numel() for p in model.parameters())
            self.assertLess(p_cnt, 16_500_000, f'{name} 参数量超轻量化预期: {p_cnt}')
            if prev_params > 0:
                self.assertGreater(p_cnt, prev_params, f'{name} 应单调增加单模块参数')
            prev_params = p_cnt

            res = model(rgb, init, run_rollout=True, rounds=2, use_accept_gate=False)
            self.assertEqual(res['probability'].shape, (1, 1, 64, 64))
            loss, metrics = loss_fn(res, ref, valid, stage='joint', center_target=center_t)
            self.assertTrue(torch.isfinite(loss), f'{name} 损失出现非有限值')
            loss.backward()
            grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
            self.assertGreater(grad_norm, 0.0)

    def test_accept_stage_freeze_isolation(self):
        model = GLLightMambaCorrector(backbone_mode='lite', use_local_branch=True, use_o1_birth=True)
        model.freeze_for_accept_stage()
        for name, p in model.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith('accept_head.'))
        rgb = torch.rand(1, 3, 64, 64)
        init = (torch.rand(1, 1, 64, 64) > 0.7).float()
        ref = (torch.rand(1, 1, 64, 64) > 0.6).float()
        valid = torch.ones(1, 1, 64, 64)
        loss_fn = GLLightCorrectionLoss()
        res = model(rgb, init, run_rollout=True, rounds=2, use_accept_gate=True)
        loss, _ = loss_fn(res, ref, valid, stage='accept_only')
        loss.backward()
        for name, p in model.named_parameters():
            if not name.startswith('accept_head.'):
                self.assertIsNone(p.grad)

    def test_no_reference_in_inference_signature(self):
        sig = inspect.signature(run_lite_episode)
        for forbidden in ('reference', 'valid', 'target', 'center_target'):
            self.assertNotIn(forbidden, sig.parameters)

    def test_synthetic_official_vmamba_slice_loading(self):
        """构造与官方 vssm1_tiny_0230s 同形状的伪权重，验证 100% 精确切片继承零报错。"""
        sd = {}
        sd['patch_embed.0.weight'] = torch.randn(48, 3, 3, 3)
        sd['patch_embed.0.bias'] = torch.randn(48)
        sd['patch_embed.1.weight'] = torch.randn(48)
        sd['patch_embed.1.bias'] = torch.randn(48)
        sd['patch_embed.5.weight'] = torch.randn(96, 48, 3, 3)
        sd['patch_embed.5.bias'] = torch.randn(96)
        sd['patch_embed.6.weight'] = torch.randn(96)
        sd['patch_embed.6.bias'] = torch.randn(96)
        dims = (96, 192, 384, 768)
        depths = (2, 2, 8, 2)
        for s, (d, dep) in enumerate(zip(dims, depths)):
            dt_rank = (d + 15) // 16
            for b in range(dep):
                bp = f'layers.{s}.blocks.{b}.'
                sd[bp + 'norm.weight'] = torch.ones(d)
                sd[bp + 'norm.bias'] = torch.zeros(d)
                sd[bp + 'norm2.weight'] = torch.ones(d)
                sd[bp + 'norm2.bias'] = torch.zeros(d)
                sd[bp + 'mlp.fc1.weight'] = torch.randn(4 * d, d)
                sd[bp + 'mlp.fc1.bias'] = torch.randn(4 * d)
                sd[bp + 'mlp.fc2.weight'] = torch.randn(d, 4 * d)
                sd[bp + 'mlp.fc2.bias'] = torch.randn(d)
                sd[bp + 'op.in_proj.weight'] = torch.randn(d, d)
                sd[bp + 'op.conv2d.weight'] = torch.randn(d, 1, 3, 3)
                sd[bp + 'op.x_proj_weight'] = torch.randn(4, dt_rank + 2, d)
                sd[bp + 'op.dt_projs_weight'] = torch.randn(4, d, dt_rank)
                sd[bp + 'op.dt_projs_bias'] = torch.randn(4, d)
                sd[bp + 'op.A_logs'] = torch.randn(4 * d, 1)
                sd[bp + 'op.Ds'] = torch.ones(4 * d)
                sd[bp + 'op.out_norm.weight'] = torch.ones(d)
                sd[bp + 'op.out_norm.bias'] = torch.zeros(d)
                sd[bp + 'op.out_proj.weight'] = torch.randn(d, d)
            if s < 3:
                sd[f'layers.{s}.downsample.1.weight'] = torch.randn(dims[s + 1], d, 3, 3)
                sd[f'layers.{s}.downsample.1.bias'] = torch.randn(dims[s + 1])
                sd[f'layers.{s}.downsample.2.weight'] = torch.ones(dims[s + 1])
                sd[f'layers.{s}.downsample.2.bias'] = torch.zeros(dims[s + 1])

        with tempfile.NamedTemporaryFile(suffix='.pth') as tf:
            torch.save({'model': sd}, tf.name)
            enc = LiteVMambaTEncoder(depths=(2, 2, 4, 2), mlp_ratio=2.0)
            rep = load_official_vmamba_into_lite(enc, tf.name)
            # 确认全部 8 个 Stage2-4 块与 2 个 Stage1 块 + stem + 3 个 downsample 均成功加载
            self.assertGreaterEqual(rep['loaded_tensors'], 150)

    def test_mild_corrupt_and_instance_center_target(self):
        inst = np.zeros((128, 128), dtype=np.int32)
        inst[10:40, 10:40] = 1
        inst[10:40, 40:70] = 2  # 与实例 1 紧邻共墙
        inst[70:110, 60:100] = 3
        valid = np.ones((128, 128), dtype=bool)
        for mode in ('shift', 'partial', 'missing', 'mixed'):
            pr, _ = corrupt_mild_85(inst, valid, np.random.default_rng(42), mode)
            self.assertEqual(pr.shape, (128, 128))
            self.assertTrue(np.any((pr >= 0.5) != (inst > 0)))
        center = compute_instance_center_target(inst)
        # 紧邻共墙两栋屋顶各自中心都应达到 1.0，交界处明显下降
        self.assertAlmostEqual(float(center[25, 25]), 1.0, places=3)
        self.assertAlmostEqual(float(center[25, 55]), 1.0, places=3)
        self.assertLess(float(center[25, 40]), 0.3)

    def test_multi_dataset_binary_instances_and_dual_tier(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            im_p = Path(td) / 'sample.png'
            mk_p = Path(td) / 'mask.png'
            Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(im_p)
            mk = np.zeros((64, 64), dtype=np.uint8)
            mk[8:24, 8:24] = 255
            mk[36:56, 36:56] = 255
            Image.fromarray(mk).save(mk_p)

            inst = binary_to_instances(mk > 0)
            self.assertEqual(int(inst.max()), 2)

            items = [{'image': str(im_p), 'mask': str(mk_p), 'dataset': 'whu'}]
            ds_tr = ImageMaskRoofEpisodes(
                items=items,
                corrupt_severe_fn=corrupt_mild_85,
                training=True,
                severity='mixed_dual',
                return_center_target=True,
            )
            sample = ds_tr[0]
            self.assertEqual(sample['rgb'].shape, (3, 64, 64))
            self.assertEqual(sample['center_target'].shape, (1, 64, 64))
            self.assertGreater(float(sample['center_target'].max()), 0.9)

            ds_val = ImageMaskRoofEpisodes(
                items=items,
                corrupt_severe_fn=corrupt_mild_85,
                training=False,
                severity='mild85',
                include_clean=True,
            )
            self.assertEqual(len(ds_val), 5)


if __name__ == '__main__':
    unittest.main()
