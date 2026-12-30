"""统一屋顶标注纠错模型 v2 单元测试（覆盖固定 ResNet18 的 5 组单因素模块配置）。"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
import unittest

import torch

PKG_PARENT = Path(__file__).resolve().parents[2]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from unified_correction import (
    DEFAULT_ACCEPT_RULE,
    UnifiedCorrectionLoss,
    UnifiedRoofCorrector,
    accept_permission,
    run_episode,
)


class TestUnifiedCorrectionR18Modules(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_no_reference_in_inference_signature(self):
        model = UnifiedRoofCorrector()
        for fn in (model.forward, run_episode):
            params = set(inspect.signature(fn).parameters)
            self.assertTrue({'reference', 'valid', 'gt', 'target'}.isdisjoint(params))

    def test_all_five_r18_module_variants_forward_backward(self):
        variants = [
            ('m0_base', dict(), 1.0, 0.0),
            ('m1_warp', dict(use_warp=True), 1.0, 0.02),
            ('m2_aspp', dict(use_aspp=True), 1.0, 0.0),
            ('m3_highfreq', dict(use_highfreq=True), 2.5, 0.0),
            ('m4_conflict', dict(use_conflict_fusion=True), 1.0, 0.0),
        ]
        rgb = torch.rand(2, 3, 128, 128)
        reference = torch.zeros(2, 1, 128, 128)
        reference[:, :, 32:80, 32:80] = 1.0
        initial = torch.zeros(2, 1, 128, 128)
        initial[:, :, 40:88, 40:88] = 1.0
        valid = torch.ones(2, 1, 128, 128)

        for name, kwargs, bw, fsw in variants:
            with self.subTest(variant=name):
                model = UnifiedRoofCorrector(encoder_name='resnet18', detach_accept_inputs=True, **kwargs)
                crit = UnifiedCorrectionLoss(boundary_weight=bw, flow_smooth_weight=fsw)
                model.train()
                res = model(rgb, initial, run_rollout=True, rounds=2, use_accept_gate=False)
                loss, metrics = crit(res, reference, valid, stage='joint')
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for branch_name, mod in (
                    ('rgb_encoder', model.rgb_encoder),
                    ('prior_encoder', model.prior_encoder),
                    ('fusions', model.fusions),
                    ('decoder', model.decoder),
                    ('rgb_head', model.rgb_head),
                    ('proposal_head', model.proposal_head),
                    ('accept_head', model.accept_head),
                ):
                    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters())
                    self.assertTrue(has_grad, f'{name} 分支 {branch_name} 未收到非零梯度')
                if kwargs.get('use_warp'):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.warp_head.parameters()))
                if kwargs.get('use_aspp'):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.aspp.parameters()))
                if kwargs.get('use_highfreq'):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.highfreq_branch.parameters()))

    def test_accept_stage_freeze_and_detach_isolation(self):
        model = UnifiedRoofCorrector(encoder_name='resnet18', use_conflict_fusion=True, detach_accept_inputs=True)
        crit = UnifiedCorrectionLoss()
        rgb = torch.rand(1, 3, 96, 96)
        initial = (torch.rand(1, 1, 96, 96) > 0.5).float()
        reference = (torch.rand(1, 1, 96, 96) > 0.5).float()
        valid = torch.ones(1, 1, 96, 96)

        res = model(rgb, initial, run_rollout=True, rounds=2, use_accept_gate=False)
        loss_acc, _ = crit(res, reference, valid, stage='accept_only')
        loss_acc.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.accept_head.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.abs().sum().item() == 0 for p in model.proposal_head.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.abs().sum().item() == 0 for p in model.rgb_encoder.parameters()))

        model.freeze_for_accept_stage()
        for name, p in model.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith('accept_head.'))

    def test_evaluate_loader_end_to_end(self):
        from unified_correction.train import evaluate_loader
        model = UnifiedRoofCorrector(encoder_name='resnet18')
        dummy_batch = {
            'rgb': torch.rand(2, 3, 64, 64),
            'initial': torch.zeros(2, 1, 64, 64),
            'reference': torch.zeros(2, 1, 64, 64),
            'valid': torch.ones(2, 1, 64, 64),
            'mode': ['shift', 'clean'],
        }
        dummy_batch['reference'][:, :, 16:48, 16:48] = 1.0
        dummy_batch['initial'][0, :, 20:52, 20:52] = 1.0
        dummy_batch['initial'][1] = dummy_batch['reference'][1]
        res = evaluate_loader(
            model, [dummy_batch], torch.device('cpu'),
            rounds=2, use_accept_gate=True, rule=DEFAULT_ACCEPT_RULE, precision='float32',
        )
        self.assertIn('final_corrupted_macro_iou', res)
        self.assertIn('final_corrupted_boundary_f1_2px', res)
        self.assertIn('clean_iou', res)
        self.assertIn('shift', res['by_mode'])
        self.assertIn('clean', res['by_mode'])


if __name__ == '__main__':
    unittest.main()
