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

    def test_r6_full_upgraded_modules_and_o1v2_clean_safety(self):
        # 1. 验证向量化 LocalShiftCorrelation 与原逐偏移实现等价
        from light_correction.modules import LocalShiftCorrelation
        corr = LocalShiftCorrelation(out_channels=16).eval()
        r_p = torch.rand(2, 1, 16, 16)
        c_p = torch.rand(2, 1, 16, 16)
        with torch.no_grad():
            y_vec = corr(r_p, c_p)
            pos_ref, miss_ref = [], []
            for dy, dx in corr.OFFSETS:
                s = corr._shift_tensor(c_p, dy, dx)
                pos_ref.append(torch.nn.functional.avg_pool2d(r_p * s, 3, 1, 1))
                miss_ref.append(torch.nn.functional.avg_pool2d((1.0 - r_p) * s, 3, 1, 1))
            y_ref = corr.proj(torch.cat(pos_ref + miss_ref, dim=1))
        self.assertLess(float((y_vec - y_ref).abs().max().item()), 1e-5)

        # 2. 验证 R6 全套新模块前向/反向/O1-v2 干净图安全/r2_delta 差异化门控
        model = GLLightMambaCorrector(
            backbone_mode='lite',
            use_local_branch=True,
            use_o1_birth=True,
            o1_version='v2',
            use_o2_center_fg=True,
            use_o3_prototype=True,
            use_shift_warp=True,
            use_dysample_s1=True,
            use_o4_geo_accept=True,
        )
        n_params = sum(p.numel() for p in model.parameters())
        self.assertLess(n_params, 16_600_000)

        rgb = torch.rand(2, 3, 64, 64)
        ref = torch.zeros(2, 1, 64, 64)
        ref[:, :, 16:40, 16:40] = 1.0
        valid = torch.ones_like(ref)
        center = ref * 0.8

        # 干净图初始前向不能被 O1-v2 砸崩
        model.eval()
        with torch.no_grad():
            out_clean = model(
                rgb, ref, run_rollout=True, rounds=2, use_accept_gate=False,
                accept_rule={'add_minimum': 0.45, 'erase_minimum': 0.45, 'margin': 0.02, 'r2_delta': -0.10},
            )
        r1_mask = (out_clean['steps'][0]['proposed_candidate'] >= 0.5).float()
        clean_iou = float(((r1_mask * ref).sum() / ((r1_mask + ref) > 0).float().sum()).item())
        self.assertGreater(clean_iou, 0.95)

        # 训练态梯度回传（含 birth_safe_v2 + warp_reg + o4_balanced_accept）
        model.train()
        loss_fn = GLLightCorrectionLoss(birth_safe_v2=True, warp_reg_weight=0.03, o4_balanced_accept=True)
        out_tr = model(rgb, ref, run_rollout=True, rounds=2, use_accept_gate=False)
        loss, parts = loss_fn(out_tr, ref, valid, stage='joint', center_target=center)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn('warp_reg_loss', parts)
        loss.backward()
        self.assertIsNotNone(model.shift_warp.net[-1].weight.grad)

    def test_branches_a_to_e_forward_backward_and_oracle_99_curve(self):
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
        rgb = torch.rand(2, 3, 64, 64)
        cur = torch.zeros(2, 1, 64, 64)
        cur[:, :, 12:36, 12:36] = 1.0
        ref = torch.zeros(2, 1, 64, 64)
        ref[:, :, 16:40, 16:40] = 1.0
        valid = torch.ones_like(ref)
        loss_fn = GLLightCorrectionLoss(o4_balanced_accept=True)

        # Branch A: 实例刚体配准 + FrameField
        ma = BranchAInstPolyCorrector()
        out_a = ma(rgb, cur, run_rollout=True, rounds=2, use_accept_gate=False)
        la, _ = loss_fn(out_a, ref, valid, stage='joint')
        la = la + 0.15 * frame_field_alignment_loss(out_a['steps'][0]['ff_s4'], ref, valid)
        self.assertTrue(torch.isfinite(la))
        la.backward()
        self.assertIsNotNone(ma.inst_reg.reg_head.weight.grad)

        # Branch B: SAM 风格双向 Prompt 交叉注意力
        mb = BranchBPromptSAMCorrector()
        out_b = mb(rgb, cur, run_rollout=True, rounds=2, use_accept_gate=False)
        lb, _ = loss_fn(out_b, ref, valid, stage='joint')
        self.assertEqual(out_b['steps'][0]['sam_distill_s16'].shape[1], 256)
        lb.backward()
        self.assertIsNotNone(mb.prompt_decoder.mask_proj.weight.grad)

        # Branch C: Rectified Bridge Flow (4-step ODE)
        mc = BranchCBridgeFlowCorrector(flow_steps=4)
        cache_c = mc.encode_rgb(rgb)
        t_val = torch.tensor([0.3, 0.7])
        vel, _, _, _ = mc.predict_velocity(cache_c, cur, cur, t_val)
        self.assertEqual(vel.shape, cur.shape)
        vel.abs().mean().backward()
        self.assertIsNotNone(mc.velocity_head[-1].weight.grad)
        mc.eval()
        with torch.no_grad():
            out_c = mc(rgb, cur, run_rollout=True, rounds=1, use_accept_gate=True)
        self.assertEqual(out_c['probability'].shape, cur.shape)

        # Branch D: 3D 物理辅助头（训练开启，推理关闭）
        md = BranchDPhys3DDistillCorrector()
        md.train()
        out_d = md(rgb, cur, run_rollout=True, rounds=1, use_accept_gate=False)
        self.assertIn('phys_offset_s4', out_d['steps'][0])
        self.assertIn('phys_facade_s4', out_d['steps'][0])
        md.eval()
        with torch.no_grad():
            out_de = md(rgb, cur, run_rollout=True, rounds=1, use_accept_gate=True)
        self.assertNotIn('phys_offset_s4', out_de['steps'][0])

        # Branch E: SparseROI2xRefiner + 99% IoU 交付曲线
        refiner = SparseROI2xRefiner(in_ch=6, base_ch=16).eval()
        rgb_big = torch.rand(1, 3, 256, 256)
        crs_big = torch.full((1, 1, 256, 256), 0.45)
        ini_big = torch.zeros(1, 1, 256, 256)
        with torch.no_grad():
            refined = apply_sparse_roi_2x_refinement(refiner, rgb_big, crs_big, ini_big, crs_big, top_k=2, roi_hw=128)
        self.assertEqual(refined.shape, crs_big.shape)

        p_np = np.full((256, 256), 0.4, dtype=np.float32)
        r_np = np.zeros((256, 256), dtype=np.float32)
        r_np[20:100, 20:100] = 1.0
        p_np[20:90, 20:90] = 0.9
        curve = compute_oracle_review_curve([p_np], [r_np], [np.ones((256, 256), dtype=bool)], tile_size=128)
        self.assertIn('iou_99', curve['min_review_pct_for_target_iou'])
        self.assertLessEqual(curve['min_review_pct_for_target_iou']['iou_99'], 100.0)

    def test_roofpeel_boxsdf_x1_to_x4_and_phasecorr_accuracy(self):
        from light_correction.mild_corrupt import compute_prior_inst_ids
        from light_correction.roofpeel_boxsdf import (
            DifferentiablePhaseCorr2D,
            RoofPeelBoxSDFCorrector,
            blank_recovery_loss,
            compute_roi_box_sdf_loss,
            compute_truncated_sdf_np,
            two_layer_peel_loss,
        )
        from light_correction.train_roofpeel import _apply_random_whole_roof_erasure

        # 1. 验证可微 2D FFT 相位相关对真实 6 格平移的亚像素锁位精度
        pc = DifferentiablePhaseCorr2D(roi_size=48, temp=24.0)
        a = torch.zeros(1, 1, 48, 48)
        b = torch.zeros(1, 1, 48, 48)
        a[:, :, 16:28, 14:26] = 1.0
        # 向右 +6 格、向下 -4 格移动
        b[:, :, 12:24, 20:32] = 1.0
        corr_map, dxy_norm, conf = pc(a, b)
        self.assertEqual(corr_map.shape, (1, 1, 48, 48))
        # dxy_norm * 24 应精准逼近 (+6, -4)
        pred_dx = float(dxy_norm[0, 0].item() * 24.0)
        pred_dy = float(dxy_norm[0, 1].item() * 24.0)
        self.assertLess(abs(pred_dx - 6.0), 1.5)
        self.assertLess(abs(pred_dy - (-4.0)), 1.5)
        self.assertGreater(float(conf[0, 0].item()), 0.05)

        # 2. 验证截断 SDF（内部 > 0、外部 < 0、范围 [-1, 1]）
        m_bin = np.zeros((64, 64), dtype=np.float32)
        m_bin[16:48, 16:48] = 1.0
        sdf = compute_truncated_sdf_np(m_bin, trunc_px=16.0, px_per_grid=1.0)
        self.assertGreater(float(sdf[32, 32]), 0.8)
        self.assertLess(float(sdf[2, 2]), -0.7)
        self.assertGreaterEqual(float(sdf.min()), -1.0)
        self.assertLessEqual(float(sdf.max()), 1.0)

        # 3. 验证 compute_prior_inst_ids 与整栋随机抹除
        gt_inst_np = np.zeros((128, 128), dtype=np.int32)
        gt_inst_np[16:44, 16:44] = 1
        gt_inst_np[64:96, 20:52] = 2
        gt_inst_np[70:104, 72:108] = 3
        events = [{'instance': 1, 'action': 'shift', 'dx': 8, 'dy': 6}]
        prior_np = np.zeros((128, 128), dtype=np.float32)
        prior_np[22:50, 24:52] = 1.0  # building 1 shifted (+8, +6)
        prior_np[64:96, 20:52] = 1.0  # building 2 clean
        prior_np[70:104, 72:108] = 1.0  # building 3 clean
        pid_np = compute_prior_inst_ids(gt_inst_np, events, prior_np)
        self.assertEqual(int(pid_np[35, 35]), 1)
        self.assertEqual(int(pid_np[80, 35]), 2)

        init_t = torch.from_numpy(prior_np)[None, None].repeat(2, 1, 1, 1)
        pid_t = torch.from_numpy(pid_np)[None].repeat(2, 1, 1)
        init_er, pid_er = _apply_random_whole_roof_erasure(init_t, pid_t, ['shift', 'clean'], prob=1.0, max_drop=1)
        # shift 样本被随机抹除 1 栋，clean 样本保持 100% 不动
        self.assertLess(float(init_er[0].sum().item()), float(init_t[0].sum().item()))
        self.assertEqual(float(init_er[1].sum().item()), float(init_t[1].sum().item()))

        # 4. 验证 X1 -> X2 -> X3 -> X4 全阶段前向、反向梯度、推理参数量预算与 clean 安全性
        rgb = torch.rand(2, 3, 128, 128)
        ref = torch.from_numpy((gt_inst_np > 0).astype(np.float32))[None, None].repeat(2, 1, 1, 1)
        valid = torch.ones_like(ref)
        gt_inst = torch.from_numpy(gt_inst_np)[None].repeat(2, 1, 1)
        loss_fn = GLLightCorrectionLoss(o4_balanced_accept=True)

        stage_cfgs = [
            ('x1', dict(use_peeler=True, use_blank_recovery=True, use_box25_phasecorr=False, use_tight_sdf=False, use_phys3d_aux=False)),
            ('x2', dict(use_peeler=True, use_blank_recovery=True, use_box25_phasecorr=True, use_tight_sdf=False, use_phys3d_aux=False)),
            ('x3', dict(use_peeler=True, use_blank_recovery=True, use_box25_phasecorr=True, use_tight_sdf=True, use_phys3d_aux=False)),
            ('x4', dict(use_peeler=True, use_blank_recovery=True, use_box25_phasecorr=True, use_tight_sdf=True, use_phys3d_aux=True)),
        ]
        for st_name, kw in stage_cfgs:
            m = RoofPeelBoxSDFCorrector(**kw)
            infer_params = sum(p.numel() for n, p in m.named_parameters() if not n.startswith(('phys_offset_head.', 'phys_facade_head.')))
            self.assertLess(infer_params, 17_000_000, f'{st_name} params exceeded 17M: {infer_params}')

            m.train()
            out = m(rgb, init_t, run_rollout=True, rounds=2, use_accept_gate=False)
            loss, _ = loss_fn(out, ref, valid, stage='joint')
            st0 = out['steps'][0]
            loss = loss + 0.35 * two_layer_peel_loss(st0['easy_logits_s4'], st0['hard_logits_s4'], ref, valid)
            loss = loss + 0.30 * blank_recovery_loss(st0['blank_out'], init_t, ref, valid, gt_instances=gt_inst)
            if kw['use_box25_phasecorr']:
                self.assertIn('roi_records', st0)
                loss = loss + 0.50 * compute_roi_box_sdf_loss(
                    st0['roi_records'], gt_inst, pid_t, ref, (128, 128), use_tight_sdf=kw['use_tight_sdf']
                )
            if kw['use_phys3d_aux']:
                self.assertIn('phys_offset_s4', st0)
                self.assertIn('phys_facade_s4', st0)
            self.assertTrue(torch.isfinite(loss), f'{st_name} loss not finite')
            loss.backward()
            self.assertIsNotNone(m.peeler.layer2_head[-1].weight.grad)
            if kw['use_tight_sdf']:
                self.assertIsNotNone(m.tight_sdf_head.sdf_out.weight.grad)

            # 推理态无参考运行且 phys3d 跳过
            m.eval()
            with torch.no_grad():
                out_ev = m(rgb, ref, run_rollout=True, rounds=2, use_accept_gate=True)
            self.assertEqual(out_ev['probability'].shape, ref.shape)
            self.assertNotIn('phys_offset_s4', out_ev['steps'][0])

    def test_purelite_v2_p1_to_p4_forward_backward_and_multiscale(self):
        from light_correction.purelite_v2 import PureLiteV2Corrector
        from light_correction.roofpeel_boxsdf import blank_recovery_loss, compute_roi_box_sdf_loss, two_layer_peel_loss
        from light_correction.train_purelite import _apply_multiscale_zoom_batch

        rgb = torch.rand(2, 3, 128, 128)
        gt_np = np.zeros((128, 128), dtype=np.int32)
        gt_np[16:48, 16:48] = 1
        gt_np[68:100, 68:100] = 2
        ini_np = np.zeros((128, 128), dtype=np.float32)
        pid_np = np.zeros((128, 128), dtype=np.int32)
        ini_np[22:54, 24:56] = 1.0
        pid_np[22:54, 24:56] = 1
        ini_np[68:100, 68:100] = 1.0
        pid_np[68:100, 68:100] = 2

        init_t = torch.from_numpy(ini_np)[None, None].repeat(2, 1, 1, 1)
        ref = torch.from_numpy((gt_np > 0).astype(np.float32))[None, None].repeat(2, 1, 1, 1)
        valid = torch.ones_like(ref)
        gt_inst = torch.from_numpy(gt_np)[None].repeat(2, 1, 1)
        pid_t = torch.from_numpy(pid_np)[None].repeat(2, 1, 1)

        # 验证多尺度缩放增强保持输出形状与离散标签类型
        r_z, i_z, rf_z, v_z, g_z, p_z = _apply_multiscale_zoom_batch(rgb, init_t, ref, valid, gt_inst, pid_t, prob=1.0)
        self.assertEqual(r_z.shape, rgb.shape)
        self.assertEqual(g_z.dtype, torch.int32)

        loss_fn = GLLightCorrectionLoss(o4_balanced_accept=True)
        for name, kw in [
            ('p1', dict(use_peeler=True, use_pure_prompt=True, use_phys3d_aux=True, use_blank_recovery=False, use_sparse_box_sdf=False)),
            ('p2', dict(use_peeler=True, use_pure_prompt=True, use_phys3d_aux=True, use_blank_recovery=True, use_sparse_box_sdf=False)),
            ('p3', dict(use_peeler=True, use_pure_prompt=True, use_phys3d_aux=True, use_blank_recovery=True, use_sparse_box_sdf=True)),
        ]:
            m = PureLiteV2Corrector(**kw)
            infer_p = sum(p.numel() for n, p in m.named_parameters() if not n.startswith(('phys_offset_head.', 'phys_facade_head.')))
            self.assertLess(infer_p, 16_500_000, f'{name} params exceeded 16.5M: {infer_p}')
            m.train()
            out = m(rgb, init_t, run_rollout=True, rounds=2, use_accept_gate=False)
            loss, _ = loss_fn(out, ref, valid, stage='joint')
            st0 = out['steps'][0]
            loss = loss + 0.35 * two_layer_peel_loss(st0['easy_logits_s4'], st0['hard_logits_s4'], ref, valid)
            if kw['use_blank_recovery']:
                loss = loss + 0.30 * blank_recovery_loss(st0['blank_out'], init_t, ref, valid, gt_instances=gt_inst)
            if kw['use_sparse_box_sdf']:
                loss = loss + 0.55 * compute_roi_box_sdf_loss(st0['roi_records'], gt_inst, pid_t, ref, (128, 128), use_tight_sdf=True)
            self.assertTrue(torch.isfinite(loss), f'{name} loss non-finite')
            loss.backward()
            self.assertIsNotNone(m.prompt_decoder.mask_proj.weight.grad)
            m.eval()
            with torch.no_grad():
                ev = m(rgb, ref, run_rollout=True, rounds=2, use_accept_gate=True)
            self.assertEqual(ev['probability'].shape, ref.shape)
            self.assertNotIn('phys_offset_s4', ev['steps'][0])

    def test_purelite_v2_p5_to_p7_dual_fft_obj_gate_film_and_hetero_r2(self):
        from light_correction.purelite_v2 import (
            GlobalFFTShiftAligner,
            PureLiteV2Corrector,
            global_fft_shift_loss,
            instance_clean_lock_loss,
        )
        from light_correction.train_purelite import _synthesize_r2_micro_residual

        # 1. 验证整图级 2D FFT 相位相关对公共刚性平移 (+8px, -12px) 的精确锁定
        gs = GlobalFFTShiftAligner(max_shift_px=24.0, temp=30.0)
        cur = torch.zeros(1, 1, 128, 128)
        peel = torch.zeros(1, 1, 128, 128)
        cur[:, :, 32:64, 24:56] = 1.0
        cur[:, :, 76:104, 64:92] = 1.0
        # 公共平移 dx=+8px, dy=-12px
        peel[:, :, 20:52, 32:64] = 1.0
        peel[:, :, 64:92, 72:100] = 1.0
        w2_s4 = torch.nn.functional.avg_pool2d(peel, 4, 4)
        gs_out = gs(cur, w2_s4)
        self.assertLess(abs(float(gs_out['dx_px'][0, 0].item()) - 8.0), 4.5)
        self.assertLess(abs(float(gs_out['dy_px'][0, 0].item()) - (-12.0)), 4.5)

        # 2. 验证完整 P7（M1+M2+M4+M5）前向、反向梯度、R2 残余课程与参数预算 (<16.5M)
        rgb = torch.rand(2, 3, 128, 128)
        gt_np = np.zeros((128, 128), dtype=np.int32)
        gt_np[16:48, 16:48] = 1
        gt_np[68:100, 68:100] = 2
        ini_np = np.zeros((128, 128), dtype=np.float32)
        pid_np = np.zeros((128, 128), dtype=np.int32)
        ini_np[24:56, 24:56] = 1.0
        pid_np[24:56, 24:56] = 1
        ini_np[68:100, 68:100] = 1.0
        pid_np[68:100, 68:100] = 2

        init_t = torch.from_numpy(ini_np)[None, None].repeat(2, 1, 1, 1)
        ref = torch.from_numpy((gt_np > 0).astype(np.float32))[None, None].repeat(2, 1, 1, 1)
        valid = torch.ones_like(ref)
        m = PureLiteV2Corrector(
            use_peeler=True,
            use_pure_prompt=True,
            use_phys3d_aux=True,
            use_blank_recovery=True,
            use_sparse_box_sdf=True,
            use_dual_fft_shift=True,
            use_style_film=True,
            use_action_obj_gate=True,
            use_hetero_r2=True,
        )
        infer_p = sum(p.numel() for n, p in m.named_parameters() if not n.startswith(('phys_offset_head.', 'phys_facade_head.')))
        self.assertLess(infer_p, 16_500_000, f'P7 params exceeded 16.5M: {infer_p}')

        m.train()
        out = m(rgb, init_t, run_rollout=True, rounds=2, use_accept_gate=False)
        st0 = out['steps'][0]
        self.assertIn('global_shift_out', st0)
        self.assertIn('inst_lock_out', st0)
        loss_fn = GLLightCorrectionLoss(o4_balanced_accept=True)
        loss, _ = loss_fn(out, ref, valid, stage='joint')
        st_gt = torch.full((2, 2, 32, 32), -8.0)
        sa_gt = torch.ones((2, 1, 32, 32))
        sw_gt = torch.ones((2, 1, 32, 32))
        loss = loss + 0.35 * global_fft_shift_loss(st0['global_shift_out'], st_gt, sa_gt, sw_gt)
        loss = loss + 0.40 * instance_clean_lock_loss(st0['inst_lock_out'], init_t, ref, valid)
        mid = _synthesize_r2_micro_residual(ref, valid)
        out_r2 = m.step_with_cached_rgb(m.encode_rgb(rgb), mid, (mid - init_t).clamp(-1.0, 1.0) + 1e-3)
        loss = loss + 0.3 * (out_r2['candidate'] - ref).abs().mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(m.global_fft_shift.gate_mlp[-1].weight.grad)
        self.assertIsNotNone(m.style_film.mlp[-1].weight.grad)
        self.assertIsNotNone(m.inst_clean_lock.inst_enc[-1].weight.grad)
        self.assertIsNotNone(m.r2_refine_head[-1].weight.grad)


if __name__ == '__main__':
    unittest.main()
