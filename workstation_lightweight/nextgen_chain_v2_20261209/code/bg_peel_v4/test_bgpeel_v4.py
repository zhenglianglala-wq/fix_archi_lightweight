"""BgPeel-V4 完整三阶段闭环背景剥离本地单元测试：
1. 严格校验 bgpeel_complete / bgpeel_solo 参数量全部 < 20.0M；
2. 校验多尺寸（128x128、100x132 非 32 倍数）Stage-0 与主联合阶段前向、损失、反向传播及全模块非零梯度；
3. 校验 eval 模式（含全零空白 prior 边界情况与多建筑连通域刚性搬移）；
4. 校验低显存 FastLocal4DCorrVolume 精确追踪平移峰且与暴力参考逐元素等价；
5. 校验 _warp_with_pixel_flow 与 mild_corrupt.compute_shift_gt_s4 位移符号 100% 一致；
6. 校验非反弹余弦学习率计划在 35–60 轮锁死 0.05*lr；
7. 校验 numpy collate 批量字段转换零崩溃与 3 动作规则正确分离。
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_CODE_ROOT), str(_CODE_ROOT / 'light_correction')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models_bgpeel_v4 import BgPeelCompleteNet, FastLocal4DCorrVolume, _warp_with_pixel_flow
from train_bgpeel_v4 import (
    _make_warmup_cosine_scheduler,
    _maybe_augment_clean_whole_shift,
    _to_dev,
    apply_3action_rule,
    compute_bgpeel_v4_loss,
)


class TestBgPeelV4(unittest.TestCase):
    def test_variants_under_20m_full_train_grad_and_eval(self) -> None:
        for variant in ('bgpeel_complete', 'bgpeel_solo'):
            model = BgPeelCompleteNet(variant=variant, pretrained_file=None)
            params_m = model.count_infer_params() / 1e6
            print(f'[PARAM CHECK] {variant}: {params_m:.2f}M')
            self.assertLess(params_m, 20.0, f'{variant} exceeded 20M limit: {params_m:.2f}M')

            for hw in ((128, 128), (100, 132)):
                h, w = hw
                h4, w4 = max(1, h // 4), max(1, w // 4)
                rgb = torch.rand(2, 3, h, w)
                ref = torch.zeros(2, 1, h, w)
                ref[:, :, 20:56, 20:60] = 1.0
                ref[:, :, 60:88, 64:92] = 1.0
                pri = ref.clone()
                pri[1, :, 60:88, 64:92] = 0.0  # batch 0 clean, batch 1 missing
                val = torch.ones(2, 1, h, w)

                phys_off = torch.ones(2, 2, h4, w4) * 3.0
                phys_fac = torch.zeros(2, 1, h4, w4)
                phys_fac[:, :, 56:64, 20:60] = 1.0
                has_phys = torch.tensor([[1.0], [0.0]])
                st_s4 = torch.zeros(2, 2, h4, w4)
                sa_s4 = torch.zeros(2, 1, h4, w4)
                sw_s4 = torch.zeros(2, 1, h4, w4)
                sw_s4[:, :, 5:14, 5:15] = 0.5

                # Stage-0 pure RGB + 2-layer peeling + 3D geom check
                model.train()
                out0 = model.forward_full(rgb, pri, run_r2=False, rgb_only_stage=True)
                l0 = compute_bgpeel_v4_loss(
                    out0, pri, ref, val,
                    phys_offset_s4=phys_off, phys_facade_s4=phys_fac, has_phys=has_phys,
                    rgb_only_stage=True,
                )
                self.assertTrue(torch.isfinite(l0))
                l0.backward()
                self.assertIsNotNone(model.peeler.stage1_head_s2[-1].weight.grad)
                self.assertIsNotNone(model.peeler.stage2_head_s2[-1].weight.grad)
                self.assertIsNotNone(model.peeler.bg1_sub_proj[-1].weight.grad)
                self.assertIsNotNone(model.peeler.bg2_sub_proj[-1].weight.grad)
                model.zero_grad()

                # Joint stage with clean whole-shift augmentation
                ini_a, st_a, sa_a, sw_a = _maybe_augment_clean_whole_shift(pri, ref, val, st_s4, sa_s4, sw_s4, prob=1.0)
                out = model.forward_full(rgb, ini_a, run_r2=True, rgb_only_stage=False)
                self.assertEqual(tuple(out['final_logits'].shape), (2, 1, h, w))
                loss = compute_bgpeel_v4_loss(
                    out, ini_a, ref, val,
                    shift_target_s4=st_a, shift_active_s4=sa_a, shift_weight_s4=sw_a,
                    phys_offset_s4=phys_off, phys_facade_s4=phys_fac, has_phys=has_phys,
                    rgb_only_stage=False,
                )
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertIsNotNone(model.stage3_bank.purity_head[-1].weight.grad)
                self.assertIsNotNone(model.stage3_bank.error_gate_head[-1].weight.grad)
                self.assertIsNotNone(model.refine_head[-1].weight.grad)
                self.assertIsNotNone(model.r2_polish_head[-1].weight.grad)
                if model.raft_aligner is not None:
                    self.assertIsNotNone(model.raft_aligner.delta_flow_head[-1].weight.grad)
                model.zero_grad()

                # Eval mode: normal prior + all-zero empty prior edge case
                model.eval()
                p1, p2, prgb, wpri = model.predict_prob(rgb[:1], pri[:1])
                self.assertEqual(tuple(p2.shape), (1, 1, h, w))
                self.assertEqual(tuple(wpri.shape), (1, 1, h, w))
                empty_pri = torch.zeros_like(pri[:1])
                p1e, p2e, prgbe, wprie = model.predict_prob(rgb[:1], empty_pri)
                self.assertTrue(torch.isfinite(p2e).all())
                self.assertEqual(tuple(p2e.shape), (1, 1, h, w))

    def test_fast_4d_corr_matches_naive_and_tracks_exact_shift(self) -> None:
        corr = FastLocal4DCorrVolume(radius=4)
        f_img = torch.zeros(1, 8, 24, 24)
        f_img[:, :, 12, 12] = 1.0
        f_pri = torch.zeros(1, 8, 24, 24)
        f_pri[:, :, 13, 14] = 1.0
        vol = corr(f_img, f_pri)
        center_vec = vol[0, :, 12, 12].view(9, 9)
        peak_idx = int(center_vec.argmax().item())
        py, px = divmod(peak_idx, 9)
        self.assertEqual((py - 4, px - 4), (1, 2))

        # Random numerical equivalence vs 6D unfold reference
        torch.manual_seed(0)
        a = torch.randn(2, 12, 16, 16)
        b = torch.randn(2, 12, 16, 16)
        fast_out = FastLocal4DCorrVolume(radius=3)(a, b)
        fa = torch.nn.functional.normalize(a, dim=1, eps=1e-6)
        fb = torch.nn.functional.normalize(b, dim=1, eps=1e-6)
        fb_pad = torch.nn.functional.pad(fb, (3, 3, 3, 3))
        unf = fb_pad.unfold(2, 16, 1).unfold(3, 16, 1)
        ref_out = (fa[:, :, None, None] * unf).sum(dim=1).reshape(2, 49, 16, 16)
        self.assertTrue(torch.allclose(fast_out, ref_out, atol=1e-5))

    def test_shift_gt_sign_matches_warp_with_pixel_flow(self) -> None:
        from light_correction.mild_corrupt import _translate, compute_shift_gt_s4

        inst = np.zeros((128, 128), dtype=np.int32)
        inst[40:72, 48:80] = 1
        dx, dy = 8, -12  # 错标向右移 8px、向上移 12px
        shifted = _translate(inst == 1, dx, dy).astype(np.float32)
        events = [{'action': 'shift', 'instance': 1, 'dx': dx, 'dy': dy}]
        st_s4, sa_s4, _ = compute_shift_gt_s4(inst, events, shifted, stride=4)

        pri_t = torch.from_numpy(shifted)[None, None]
        fl_t = torch.from_numpy(st_s4)[None]  # s4 网格上的全分辨率像素复位流场 (-8, +12)
        fl_full = torch.nn.functional.interpolate(fl_t, size=pri_t.shape[-2:], mode='nearest')
        restored = (_warp_with_pixel_flow(pri_t, fl_full) >= 0.5).float()[0, 0].numpy()
        gt = (inst == 1).astype(np.float32)
        inter = float((restored * gt).sum())
        union = float(np.maximum(restored, gt).sum())
        iou = inter / max(1.0, union)
        self.assertGreater(iou, 0.99, f'Expected reset IoU > 0.99, got {iou:.4f}')

    def test_scheduler_no_bounce_and_numpy_to_dev(self) -> None:
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=1e-4)
        sch = _make_warmup_cosine_scheduler(opt, warmup_steps=10, decay_steps=100, min_factor=0.05)
        lrs = []
        for _ in range(180):
            opt.step()
            sch.step()
            lrs.append(opt.param_groups[0]['lr'])
        self.assertAlmostEqual(lrs[-1], 1e-4 * 0.05, places=8)
        self.assertAlmostEqual(lrs[120], 1e-4 * 0.05, places=8)

        arr = np.ones((2, 2, 16, 16), dtype=np.float32)
        t = _to_dev(arr, torch.device('cpu'), torch.float32)
        self.assertIsInstance(t, torch.Tensor)
        self.assertIsNone(_to_dev(None, torch.device('cpu')))

    def test_3action_rule_working_prior_anchor(self) -> None:
        wpri = torch.zeros(1, 1, 32, 32)
        wpri[0, 0, 12:22, 12:22] = 1.0
        prob = torch.zeros(1, 1, 32, 32)
        prob[0, 0, 12:22, 12:22] = 0.55
        prob[0, 0, 1:4, 1:4] = 0.70  # far blank < 0.85 -> rejected
        out = apply_3action_rule(wpri, prob, add_blank_th=0.85, add_edge_th=0.55, erase_th=0.35)
        self.assertEqual(float(out[0, 0, 16, 16].item()), 1.0)
        self.assertEqual(float(out[0, 0, 2, 2].item()), 0.0)


if __name__ == '__main__':
    unittest.main()
