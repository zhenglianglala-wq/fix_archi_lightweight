"""Light-V3 四大范式（Q1–Q4）全覆盖本地单元测试：
1. 严格校验 4 个模型参数量全部 < 20.0M；
2. 校验原生多尺寸（128x128 / 100x132 非32倍数）训练+评估全链路前向、compute_v3_loss 与反向传播；
3. 校验 Q1 的 4D 相关体对人工平移 (dx, dy) 响应精确，且 eval 模式刚性搬移无报错；
4. 校验 3 动作门控规则（空白远区 / 建筑邻边 / 建筑内部）精准分离。
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_v3 import LightV3ParadigmNet, Local4DCorrVolume
from train_v3 import _maybe_inject_exact_rigid_shift, apply_3action_rule, compute_v3_loss


class TestLightV3Paradigms(unittest.TestCase):
    def test_all_four_variants_under_20m_full_train_and_eval_loss(self) -> None:
        for variant in ('q1_raft_corr', 'q2_hires_geom3d', 'q3_incontext_query', 'q4_trinity_20m'):
            model = LightV3ParadigmNet(variant=variant, pretrained_file=None)
            params_m = model.count_infer_params() / 1e6
            print(f'[PARAM CHECK] {variant}: {params_m:.2f}M')
            self.assertLess(params_m, 20.0, f'{variant} exceeded 20M limit: {params_m:.2f}M')

            for hw in ((128, 128), (100, 132)):
                h, w = hw
                rgb = torch.rand(2, 3, h, w)
                ref = torch.zeros(2, 1, h, w)
                ref[:, :, 24:56, 24:60] = 1.0
                pri = ref.clone()
                pri[1, :, 24:40, 24:40] = 0.0  # batch 0 clean, batch 1 partial
                val = torch.ones(2, 1, h, w)
                phys_off = torch.ones(2, 2, h // 4, w // 4) * 3.0
                phys_fac = torch.zeros(2, 1, h // 4, w // 4)
                has_phys = torch.tensor([[1.0], [0.0]])

                model.train()
                ini_s, sh_gt, is_sh = _maybe_inject_exact_rigid_shift(pri, ref, val, prob=1.0)
                # Stage-0 pure RGB+3D check
                if model.use_geom3d:
                    out0 = model.forward_full(rgb, ini_s, run_r2=False, rgb_only_stage=True)
                    l0 = compute_v3_loss(model, out0, ini_s, ref, val, phys_offset_s4=phys_off, phys_facade_s4=phys_fac, has_phys=has_phys, rgb_only_stage=True)
                    self.assertTrue(torch.isfinite(l0))
                    l0.backward()
                    model.zero_grad()

                # Main joint stage check
                out = model.forward_full(rgb, ini_s, run_r2=True, rgb_only_stage=False)
                self.assertEqual(tuple(out['final_logits'].shape), (2, 1, h, w))
                loss = compute_v3_loss(
                    model,
                    out,
                    ini_s,
                    ref,
                    val,
                    shift_gt=sh_gt,
                    is_shifted=is_sh,
                    phys_offset_s4=phys_off,
                    phys_facade_s4=phys_fac,
                    has_phys=has_phys,
                    rgb_only_stage=False,
                )
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                model.zero_grad()

                # Eval mode check (triggers rigid connected-component warping in Q1/Q4)
                model.eval()
                p1, p2, prgb = model.predict_prob(rgb[:1], pri[:1])
                self.assertEqual(tuple(p1.shape), (1, 1, h, w))
                self.assertEqual(tuple(p2.shape), (1, 1, h, w))
                self.assertEqual(tuple(prgb.shape), (1, 1, h, w))

    def test_4d_correlation_volume_tracks_exact_shift(self) -> None:
        corr = Local4DCorrVolume(radius=4)
        f_img = torch.zeros(1, 8, 24, 24)
        f_img[:, :, 12, 12] = 1.0
        f_pri = torch.zeros(1, 8, 24, 24)
        f_pri[:, :, 13, 14] = 1.0
        vol = corr(f_img, f_pri)
        center_vec = vol[0, :, 12, 12].view(9, 9)
        peak_idx = int(center_vec.argmax().item())
        py, px = divmod(peak_idx, 9)
        self.assertEqual((py - 4, px - 4), (1, 2))

    def test_3action_rule_separates_blank_edge_and_fg(self) -> None:
        pri = torch.zeros(1, 1, 32, 32)
        pri[0, 0, 10:20, 10:20] = 1.0
        prob = torch.zeros(1, 1, 32, 32)
        prob[0, 0, 10:20, 10:20] = 0.45  # inside fg (> erase_th=0.35 -> keep)
        prob[0, 0, 10:20, 20:22] = 0.65  # near edge (<=8px, >= add_edge_th=0.60 -> add)
        prob[0, 0, 0:3, 0:3] = 0.75  # far blank (>8px, < add_blank_th=0.85 -> reject!)
        out = apply_3action_rule(pri, prob, add_blank_th=0.85, add_edge_th=0.60, erase_th=0.35)
        self.assertEqual(float(out[0, 0, 15, 15].item()), 1.0)
        self.assertEqual(float(out[0, 0, 15, 21].item()), 1.0)
        self.assertEqual(float(out[0, 0, 1, 1].item()), 0.0)


if __name__ == '__main__':
    unittest.main()
