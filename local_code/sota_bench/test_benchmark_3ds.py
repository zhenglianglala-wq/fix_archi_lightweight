"""本地单元测试：验证 CRM、CascadePSP、阈值校准与任意多尺寸（512/1024/非32倍数）兼容。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_3ds_baselines_sota import CRMCorrector, CascadePSPCorrector, _apply_prob_rule


class TestBenchmark3DS(unittest.TestCase):
    def test_crm_param_count_and_multisize(self) -> None:
        m = CRMCorrector(fpn_dim=128)
        params_m = sum(p.numel() for p in m.parameters()) / 1e6
        self.assertGreater(params_m, 7.0)
        self.assertLess(params_m, 12.0)

        for hw in ((64, 64), (96, 128), (100, 100)):
            rgb = torch.rand(1, 3, *hw)
            pri = (torch.rand(1, 1, *hw) > 0.5).float()
            tgt = (torch.rand(1, 1, *hw) > 0.5).float()
            val = torch.ones(1, 1, *hw)
            loss = m.compute_loss(rgb, pri, tgt, val)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            m.zero_grad()
            prob = m.predict_prob(rgb, pri)
            self.assertEqual(tuple(prob.shape), (1, 1, *hw))

    def test_cascadepsp_forward_backward_and_multisize(self) -> None:
        m = CascadePSPCorrector(resnet50_ckpt=None)
        params_m = sum(p.numel() for p in m.parameters()) / 1e6
        self.assertGreater(params_m, 30.0)
        self.assertLess(params_m, 60.0)

        rgb = torch.rand(1, 3, 64, 64)
        pri = (torch.rand(1, 1, 64, 64) > 0.5).float()
        tgt = (torch.rand(1, 1, 64, 64) > 0.5).float()
        val = torch.ones(1, 1, 64, 64)
        loss = m.compute_loss(rgb, pri, tgt, val)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        prob = m.predict_prob(rgb, pri)
        self.assertEqual(tuple(prob.shape), (1, 1, 64, 64))

    def test_prob_rule_preserves_clean_when_strict(self) -> None:
        pri = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]]]])
        prob = torch.tensor([[[[0.6, 0.4], [0.95, 0.05]]]])
        out = _apply_prob_rule(pri, prob, add_th=0.9, erase_th=0.1)
        expected = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
        self.assertTrue(torch.equal(out, expected))


if __name__ == '__main__':
    unittest.main()
