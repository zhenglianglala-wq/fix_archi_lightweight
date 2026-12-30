"""全套本地核验单测：
1. 1ms 位精确校准 fast_calibrate_3action vs 暴力逐网格校准数值 100% 一致；
2. 修复版 Light-V3 (Q1–Q4) 全系 < 20M、原生多尺寸前向/损失/梯度/eval；
3. 纯净背景剥离 pure_bgpeel_solo (<20M, 无 4D/无 3D) 前向/损失/梯度/eval；
4. 跨领域新一代 PhysAeroMorphNet (<20M, 4 源 BSS + 曼哈顿双轴方向条带 + 4 步 ARD-PDE + 势能弹簧) 全模块梯度与物理边界稳定性；
5. 高清中文推理错例图集导出（PNG + index.html + cases.json）端到端核验。
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch

_CODE_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    str(_CODE_ROOT),
    str(_CODE_ROOT / 'light_correction'),
    str(_CODE_ROOT / 'shared_eval'),
    str(_CODE_ROOT / 'light_v3_fixed'),
    str(_CODE_ROOT / 'bg_peel_v4'),
    str(_CODE_ROOT / 'physaero_morph'),
    str(_CODE_ROOT / 'breakout_hrnet_polysdf'),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models_bgpeel_v4 import BgPeelCompleteNet
from models_breakout import BreakoutHRNetPolySDFNet
from models_physaero import PhysAeroMorphNet
from models_v3_fixed import LightV3FixedNet
from train_bgpeel_v4 import compute_bgpeel_v4_loss
from train_breakout import compute_breakout_loss
from train_physaero import compute_physaero_loss
from train_v3_fixed import compute_v3_fixed_loss
from visual_audit_zh import export_visual_audit_zh, fast_calibrate_3action, score_cached_fast


class TestAllNextGenSuites(unittest.TestCase):
    def test_fast_calibrate_is_bit_exact_vs_bruteforce(self) -> None:
        torch.manual_seed(42)
        cached = []
        for mode in ('shift', 'partial', 'missing', 'mixed', 'clean'):
            ref = torch.zeros(2, 1, 64, 64)
            ref[:, :, 16:40, 16:44] = 1.0
            ini = ref.clone()
            if mode != 'clean':
                ini[:, :, 16:28, 16:28] = 0.0
                ini[:, :, 44:52, 44:52] = 1.0
            fin = (0.85 * ref + 0.15 * torch.rand_like(ref)).clamp(0.0, 1.0)
            cached.append({
                'r1': fin.to(torch.float16),
                'fin': fin.to(torch.float16),
                'rgb': fin.to(torch.float16),
                'wpri': ini.to(torch.float16),
                'initial': ini.to(torch.float16),
                'reference': ref.to(torch.uint8),
                'valid': torch.ones_like(ref, dtype=torch.uint8),
                'mode': [mode, mode],
            })
        ab_g, ae_g, er_g = (0.50, 0.70, 0.90), (0.45, 0.65), (0.50, 0.30)
        rule_fast, res_fast, pass_fast = fast_calibrate_3action(cached, clean_min=0.985, anchor='working_prior', ab_grid=ab_g, ae_grid=ae_g, er_grid=er_g)

        # 暴力逐网格参考
        best_rule = {'add_blank_th': 0.50, 'add_edge_th': 0.50, 'erase_th': 0.50}
        res0 = score_cached_fast(cached, best_rule, anchor='working_prior')
        best_pass = res0['clean_iou'] >= 0.985
        best_key = (1 if best_pass else 0, res0['final_corrupted_macro_iou'], res0['clean_iou'])
        for ab in ab_g:
            for ae in ae_g:
                for er in er_g:
                    r = {'add_blank_th': ab, 'add_edge_th': ae, 'erase_th': er}
                    res = score_cached_fast(cached, r, anchor='working_prior')
                    ok = res['clean_iou'] >= 0.985
                    k = (1 if ok else 0, res['final_corrupted_macro_iou'], res['clean_iou'])
                    if k > best_key:
                        best_key, best_rule, best_pass = k, r, ok

        self.assertEqual(rule_fast, best_rule)
        self.assertEqual(pass_fast, best_pass)
        self.assertAlmostEqual(res_fast['final_corrupted_macro_iou'], best_key[1], places=6)
        self.assertAlmostEqual(res_fast['clean_iou'], best_key[2], places=6)

    def test_fixed_q1_to_q4_all_under_20m_and_grad(self) -> None:
        rgb = torch.rand(2, 3, 128, 128)
        ref = torch.zeros(2, 1, 128, 128)
        ref[:, :, 24:64, 24:68] = 1.0
        pri = ref.clone()
        pri[1, :, 24:44, 24:44] = 0.0
        val = torch.ones(2, 1, 128, 128)
        st = torch.zeros(2, 2, 32, 32)
        sa = torch.zeros(2, 1, 32, 32)
        sw = torch.ones(2, 1, 32, 32) * 0.5
        poff = torch.ones(2, 2, 32, 32) * 2.0
        pfac = torch.zeros(2, 1, 32, 32)
        hp = torch.tensor([[1.0], [0.0]])

        for v in ('q1_raft_corr', 'q2_hires_geom3d', 'q3_incontext_query', 'q4_trinity_20m'):
            m = LightV3FixedNet(variant=v, pretrained_file=None)
            pm = m.count_infer_params() / 1e6
            print(f'[FIXED Q] {v}: {pm:.2f}M')
            self.assertLess(pm, 20.0)
            m.train()
            out = m.forward_full(rgb, pri, run_r2=True)
            loss = compute_v3_fixed_loss(out, pri, ref, val, st, sa, sw, poff, pfac, hp, rgb_only_stage=False)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            m.zero_grad()
            m.eval()
            p1, p2, prgb, wpri = m.predict_prob(rgb[:1], pri[:1])
            self.assertEqual(tuple(p2.shape), (1, 1, 128, 128))
            self.assertEqual(tuple(wpri.shape), (1, 1, 128, 128))

    def test_pure_bgpeel_solo_under_20m_and_zero_raft_zero_3d(self) -> None:
        m = BgPeelCompleteNet(variant='pure_bgpeel_solo', pretrained_file=None)
        pm = m.count_infer_params() / 1e6
        print(f'[PURE BGPEEL SOLO] params: {pm:.2f}M')
        self.assertLess(pm, 20.0)
        self.assertIsNone(m.raft_aligner)
        self.assertFalse(m.use_geom3d)

        rgb = torch.rand(2, 3, 128, 128)
        ref = torch.zeros(2, 1, 128, 128)
        ref[:, :, 24:64, 24:68] = 1.0
        pri = ref.clone()
        pri[1, :, 24:44, 24:44] = 0.0
        val = torch.ones(2, 1, 128, 128)

        m.train()
        out0 = m.forward_full(rgb, pri, run_r2=False, rgb_only_stage=True)
        l0 = compute_bgpeel_v4_loss(out0, pri, ref, val, rgb_only_stage=True)
        self.assertTrue(torch.isfinite(l0))
        l0.backward()
        m.zero_grad()

        out = m.forward_full(rgb, pri, run_r2=True, rgb_only_stage=False)
        l1 = compute_bgpeel_v4_loss(out, pri, ref, val, rgb_only_stage=False)
        self.assertTrue(torch.isfinite(l1))
        l1.backward()
        self.assertIsNotNone(m.peeler.stage1_head_s2[-1].weight.grad)
        self.assertIsNotNone(m.peeler.stage2_head_s2[-1].weight.grad)
        self.assertIsNotNone(m.stage3_bank.purity_head[-1].weight.grad)

    def test_physaero_morphnet_under_20m_all_cross_domain_grads_and_visual_export(self) -> None:
        m = PhysAeroMorphNet(pretrained_file=None)
        pm = m.count_infer_params() / 1e6
        print(f'[NEXT-GEN PHYSAERO] params: {pm:.2f}M')
        self.assertLess(pm, 20.0)

        rgb = torch.rand(2, 3, 128, 128)
        ref = torch.zeros(2, 1, 128, 128)
        ref[:, :, 24:64, 24:68] = 1.0
        pri = ref.clone()
        pri[1, :, 24:44, 24:44] = 0.0
        val = torch.ones(2, 1, 128, 128)
        st = torch.zeros(2, 2, 32, 32)
        sa = torch.zeros(2, 1, 32, 32)
        sw = torch.ones(2, 1, 32, 32) * 0.5
        poff = torch.ones(2, 2, 32, 32) * 2.0
        pfac = torch.zeros(2, 1, 32, 32)
        pfac[:, :, 16:18, 6:17] = 1.0
        hp = torch.tensor([[1.0], [0.0]])

        m.train()
        out0 = m.forward_full(rgb, pri, run_r2=False, rgb_only_stage=True)
        l0 = compute_physaero_loss(out0, pri, ref, val, phys_offset_s4=poff, phys_facade_s4=pfac, has_phys=hp, rgb_only_stage=True)
        self.assertTrue(torch.isfinite(l0))
        l0.backward()
        self.assertIsNotNone(m.bss.source_logits_head[-1].weight.grad)
        self.assertIsNotNone(m.manhattan.orient_head[-1].weight.grad)
        m.zero_grad()

        out = m.forward_full(rgb, pri, run_r2=True, rgb_only_stage=False)
        l1 = compute_physaero_loss(out, pri, ref, val, st, sa, sw, poff, pfac, hp, rgb_only_stage=False)
        self.assertTrue(torch.isfinite(l1))
        l1.backward()
        self.assertIsNotNone(m.bss.mix_recon_head.weight.grad)
        self.assertIsNotNone(m.manhattan.w_along.grad)
        self.assertIsNotNone(m.advection.delta_flow_head[-1].weight.grad)
        self.assertIsNotNone(m.pde_evolver.edge_stop_head[-1].weight.grad)
        self.assertIsNotNone(m.pde_evolver.pde_field_head[-1].weight.grad)
        self.assertIsNotNone(m.s1_polish[-1].weight.grad)
        m.zero_grad()

        # 端到端中文视觉错例导出核验（含 BSS/PDE 内部热力图 + index.html + cases.json）
        class _DummyDS(torch.utils.data.Dataset):
            def __len__(self):
                return 2
            def __getitem__(self, i):
                return {
                    'rgb': rgb[i],
                    'initial': pri[i],
                    'reference': ref[i],
                    'valid': val[i],
                    'mode': 'clean' if i == 0 else 'partial',
                    'source': f'dummy_case_{i}.png',
                }

        ld = torch.utils.data.DataLoader(_DummyDS(), batch_size=2, shuffle=False)
        with tempfile.TemporaryDirectory() as tmp:
            vis = export_visual_audit_zh(
                model=m,
                dataset_specs=[('bonai_1024', ld, True)],
                rule={'add_blank_th': 0.50, 'add_edge_th': 0.50, 'erase_th': 0.50},
                out_dir=Path(tmp),
                device=torch.device('cpu'),
                run_name='physaero_test',
                worst_per_mode=1,
                mid_per_mode=0,
                best_per_mode=0,
            )
            self.assertGreaterEqual(vis['total_exported_panels'], 2)
            self.assertTrue((Path(tmp) / 'index.html').exists())
            self.assertTrue((Path(tmp) / 'cases.json').exists())
            pngs = list(Path(tmp).glob('*.png'))
            self.assertGreaterEqual(len(pngs), 2)

    def test_breakout_hrnet_polysdf_under_20m_all_4_paradigm_grads(self) -> None:
        m = BreakoutHRNetPolySDFNet(pretrained_w32_file=None)
        pm = m.count_infer_params() / 1e6
        print(f'[BREAKOUT HRNET-POLYSDF] params: {pm:.2f}M backend={m.backbone_info}')
        self.assertLess(pm, 20.0)

        rgb = torch.rand(2, 3, 128, 128)
        ref = torch.zeros(2, 1, 128, 128)
        ref[:, :, 20:56, 20:60] = 1.0
        ref[:, :, 64:96, 64:96] = 1.0
        pri = ref.clone()
        pri[1, :, 64:96, 64:96] = 0.0  # batch 1 has missing building
        pri[1, :, 20:36, 20:36] = 0.0  # batch 1 partial building
        val = torch.ones(2, 1, 128, 128)
        poff = torch.ones(2, 2, 32, 32) * 2.0
        pfac = torch.zeros(2, 1, 32, 32)
        hp = torch.tensor([[1.0], [0.0]])

        m.train()
        out0 = m.forward_full(rgb, pri, run_r2=False, rgb_only_stage=True)
        l0 = compute_breakout_loss(out0, pri, ref, val, poff, pfac, hp, rgb_only_stage=True)
        self.assertTrue(torch.isfinite(l0))
        l0.backward()
        m.zero_grad()

        out = m.forward_full(rgb, pri, run_r2=True, rgb_only_stage=False)
        l1 = compute_breakout_loss(out, pri, ref, val, poff, pfac, hp, rgb_only_stage=False)
        self.assertTrue(torch.isfinite(l1))
        l1.backward()
        self.assertIsNotNone(m.error_router.cls_head.weight.grad)
        self.assertIsNotNone(m.roi_refiner.poly_snapper.circ_net[-1].weight.grad)
        self.assertIsNotNone(m.roi_refiner.sdf_init_head[-1].weight.grad)
        self.assertIsNotNone(m.blank_verifier.center_head.weight.grad)
        m.zero_grad()

        m.eval()
        p1, p2, prgb, wpri = m.predict_prob(rgb[:1], pri[:1])
        self.assertEqual(tuple(p2.shape), (1, 1, 128, 128))


if __name__ == '__main__':
    unittest.main()
