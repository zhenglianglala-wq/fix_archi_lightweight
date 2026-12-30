"""OverLoCK-T + 冻结 DINOv3-ViT-S/16 全链路本地 CPU 单元测试（覆盖 E1-E6 消融、冻结约束、O4 校准等价与多数据集加载）。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / 'region_guard') not in sys.path:
    sys.path.insert(0, str(CODE_DIR / 'region_guard'))

from light_correction.mild_corrupt import collate_lite_episodes
from overlock_dino_correction.datasets_multi import DualTierMixedTrainEpisodes, ExternalRoofEvalDataset
from overlock_dino_correction.dinov3_vits16 import DINOv3ViTS16, FrozenDinoV3Adapter
from overlock_dino_correction.losses import OverLoCKDinoLoss
from overlock_dino_correction.model import OverLoCKDinoCorrector, accept_permission, run_episode
from overlock_dino_correction.modules import compute_prior_distance_field
from overlock_dino_correction.train_overlock_dino import calibrate_grid_fast, evaluate_loader

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs'


class _MiniEvalDataset(Dataset):
    def __init__(self, n: int = 3, hw: int = 64):
        self.items = []
        g = torch.Generator().manual_seed(42)
        modes = ['missing', 'shift', 'clean']
        for i in range(n):
            rgb = torch.rand(3, hw, hw, generator=g)
            ref = torch.zeros(1, hw, hw)
            ref[:, 12:36, 12:36] = 1.0
            ref[:, 40:56, 40:56] = 1.0
            init = ref.clone()
            if modes[i % 3] == 'missing':
                init[:, 40:56, 40:56] = 0.0
            elif modes[i % 3] == 'shift':
                init = torch.roll(ref, shifts=4, dims=-1)
            self.items.append({
                'rgb': rgb,
                'initial': init,
                'reference': ref,
                'valid': torch.ones(1, hw, hw),
                'mode': modes[i % 3],
                'source': f'mini_{i}',
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def _build_mini_from_config(cfg_name: str) -> tuple[OverLoCKDinoCorrector, dict]:
    cfg = json.loads((CONFIG_DIR / cfg_name).read_text(encoding='utf-8'))
    m = cfg['model']
    model = OverLoCKDinoCorrector(
        encoder_name='dummy_overlock',
        use_dino=bool(m['use_dino']),
        dino_weight_file=None,
        dino_embed_dim=48,
        dino_depth=4,
        dino_num_heads=4,
        use_o1_birth=bool(m['use_o1_birth']),
        use_o2_center=bool(m['use_o2_center']),
        use_o3_prototype=bool(m['use_o3_prototype']),
        use_h1_detail=bool(m['use_h1_detail']),
        use_o4_decoupled_accept=bool(m['use_o4_decoupled_accept']),
        logit_scale=float(m['logit_scale']),
        detach_accept_inputs=bool(m['detach_accept_inputs']),
    )
    return model, cfg


class TestOverLoCKDinoCorrection(unittest.TestCase):
    def test_dinov3_shapes_and_strict_freeze(self):
        vit = DINOv3ViTS16(embed_dim=48, depth=4, num_heads=4, patch_size=16)
        x = torch.randn(2, 3, 96, 128)
        outs = vit.forward_intermediates(x, indices=(1, 2, 3))
        self.assertEqual(len(outs), 3)
        for o in outs:
            self.assertEqual(o.shape, (2, 48, 6, 8))

        adapter = FrozenDinoV3Adapter(weight_path=None, extract_layers=(1, 2, 3), embed_dim=48, depth=4, num_heads=4)
        adapter.train(True)
        self.assertFalse(adapter.backbone.training)
        self.assertTrue(all(not p.requires_grad for p in adapter.parameters()))
        feats, dino_norm = adapter(x)
        self.assertEqual(dino_norm.shape, (2, 48, 6, 8))
        norms = dino_norm.norm(dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

    def test_prior_distance_field(self):
        empty = torch.zeros(1, 1, 64, 64)
        d_empty = compute_prior_distance_field(empty)
        self.assertTrue(torch.allclose(d_empty, torch.ones_like(d_empty)))

        mask = torch.zeros(1, 1, 64, 64)
        mask[:, :, 20:30, 20:30] = 1.0
        d = compute_prior_distance_field(mask)
        self.assertEqual(float(d[0, 0, 25, 25]), 0.0)
        self.assertGreater(float(d[0, 0, 25, 35]), float(d[0, 0, 25, 31]))
        # (0, 0) 距离 (20, 20) 为 20px (<32px) -> 7/8=0.875；(63, 63) 距离 (29, 29) 为 34px (>32px) -> 1.0
        self.assertAlmostEqual(float(d[0, 0, 0, 0]), 0.875, places=5)
        self.assertEqual(float(d[0, 0, 63, 63]), 1.0)

    def test_all_e1_to_e6_forward_backward_and_stages(self):
        cfgs = [
            'e1_overlock_dino.json',
            'e2_o1_birth.json',
            'e3_o2_center.json',
            'e4_o3_proto.json',
            'e5_h1_detail.json',
            'e6_o4_accept.json',
        ]
        torch.manual_seed(123)
        rgb = torch.rand(2, 3, 64, 64)
        ref = torch.zeros(2, 1, 64, 64)
        ref[:, :, 8:28, 8:28] = 1.0
        ref[:, :, 36:56, 36:56] = 1.0
        init = ref.clone()
        init[0, :, 36:56, 36:56] = 0.0  # missing building
        init[1] = torch.roll(ref[1], shifts=3, dims=-1)  # shifted
        valid = torch.ones(2, 1, 64, 64)
        center_t = ref * 0.8

        for cfg_name in cfgs:
            with self.subTest(cfg=cfg_name):
                model, cfg = _build_mini_from_config(cfg_name)
                loss_fn = OverLoCKDinoLoss(**cfg['loss_weights'])

                # 确认 O1 无负偏置压制
                if model.birth_head is not None:
                    self.assertTrue(torch.allclose(model.birth_head.net[-1].bias, torch.zeros_like(model.birth_head.net[-1].bias)))

                # Stage 1: joint
                model.unfreeze_all()
                model.train()
                self.assertTrue(all(not p.requires_grad for p in model.dino_adapter.parameters()))
                self.assertFalse(model.dino_adapter.backbone.training)

                res = model(rgb, init, run_rollout=True, rounds=2, use_accept_gate=False)
                loss, stats = loss_fn(res, ref, valid, stage='joint', center_target=center_t)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()

                self.assertTrue(all(p.grad is None for p in model.dino_adapter.parameters()))
                self.assertIsNotNone(model.dino_injector.inj_s16.gamma.grad)
                if model.birth_head is not None:
                    self.assertIsNotNone(model.birth_head.net[-1].weight.grad)
                    self.assertGreater(float(model.birth_head.net[-1].weight.grad.abs().sum()), 0.0)
                if model.center_head is not None:
                    self.assertIsNotNone(model.center_head.fuse[-1].weight.grad)
                if model.proto_matcher is not None:
                    self.assertIsNotNone(model.proto_matcher.pos_queries.grad)
                if model.detail_stem is not None:
                    self.assertIsNotNone(model.detail_stem.net[0].weight.grad)

                # Stage 2: accept_only
                model.zero_grad(set_to_none=True)
                model.freeze_for_accept_stage()
                for name, p in model.named_parameters():
                    self.assertEqual(p.requires_grad, name.startswith('accept_head.'))
                res2 = model(rgb, init, run_rollout=True, rounds=2, use_accept_gate=True, accept_rule=cfg['default_accept_rule'])
                loss2, _ = loss_fn(res2, ref, valid, stage='accept_only')
                self.assertTrue(torch.isfinite(loss2))
                loss2.backward()
                self.assertIsNotNone(model.accept_head.classifier[-1].weight.grad)
                self.assertIsNone(model.proposal_head[-1].weight.grad)

                model.unfreeze_all()
                self.assertTrue(all(not p.requires_grad for p in model.dino_adapter.parameters()))

    def test_non_multiple_size_and_o4_birth_threshold(self):
        model, cfg = _build_mini_from_config('e6_o4_accept.json')
        model.eval()
        rgb = torch.rand(1, 3, 70, 86)
        init = torch.zeros(1, 1, 70, 86)
        init[:, :, 10:25, 10:25] = 1.0
        with torch.no_grad():
            res = run_episode(model, rgb, init, rounds=2, use_accept_gate=True, accept_rule=cfg['default_accept_rule'])
        self.assertEqual(res['probability'].shape, (1, 1, 70, 86))

        # 验证 O4 birth_minimum 与 add_minimum 独立生效
        cur = torch.zeros(1, 1, 16, 16)
        cand = torch.ones(1, 1, 16, 16)
        # 构造 softmax 后 p_accept = 0.60, p_reject = 0.20, p_neutral = 0.20
        logits = torch.zeros(1, 3, 16, 16)
        logits[:, 0] = float(np.log(0.60))
        logits[:, 1] = float(np.log(0.20))
        logits[:, 2] = float(np.log(0.20))
        dist = torch.zeros(1, 1, 16, 16)
        dist[:, :, :, 8:] = 0.8  # 右半区属于空白区新建 add_birth
        rule = {'add_minimum': 0.70, 'birth_minimum': 0.50, 'erase_minimum': 0.70, 'margin': 0.05}
        perm = accept_permission(cur, cand, logits, rule, dist_prior=dist)
        self.assertFalse(bool(perm[0, 0, 8, 2]))  # 左半区受 add_minimum=0.70 阻拦
        self.assertTrue(bool(perm[0, 0, 8, 12]))  # 右半区受 birth_minimum=0.50 放行

    def test_calibrate_grid_fast_matches_evaluate_loader(self):
        ds = _MiniEvalDataset(n=3, hw=64)
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_lite_episodes)
        for cfg_name, rules in [
            ('e5_h1_detail.json', [{'add_minimum': 0.50, 'erase_minimum': 0.50, 'margin': 0.03}]),
            ('e6_o4_accept.json', [{'add_minimum': 0.60, 'birth_minimum': 0.45, 'erase_minimum': 0.55, 'margin': 0.03}]),
        ]:
            model, _ = _build_mini_from_config(cfg_name)
            model.eval()
            _, fast_res, _ = calibrate_grid_fast(model, loader, torch.device('cpu'), rounds=2, rules=rules, precision='float32')
            slow_res = evaluate_loader(model, loader, torch.device('cpu'), rounds=2, use_accept_gate=True, rule=rules[0], precision='float32')
            self.assertEqual(fast_res['final_corrupted_macro_iou'], slow_res['final_corrupted_macro_iou'])
            self.assertEqual(fast_res['clean_iou'], slow_res['clean_iou'])
            self.assertEqual(fast_res['initial_corrupted_macro_iou'], slow_res['initial_corrupted_macro_iou'])
            self.assertEqual(fast_res['round1_corrupted_macro_iou'], slow_res['round1_corrupted_macro_iou'])

            # 验证两段式初筛在多规则下运行无误
            many_rules = [
                {'add_minimum': a, 'erase_minimum': e, 'margin': 0.05}
                for a in (0.45, 0.55, 0.65, 0.75)
                for e in (0.45, 0.60, 0.75)
            ]
            chosen_rule, chosen_res, _ = calibrate_grid_fast(
                model, loader, torch.device('cpu'), rounds=2, rules=many_rules, precision='float32', stage2_topk=4
            )
            self.assertIn(chosen_rule, many_rules)
            self.assertIn('final_corrupted_macro_iou', chosen_res)

    def test_pure_mild85_train_ratios(self):
        from data import corrupt_input as corrupt_severe_fn

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / 'datasets' / 'BONAI' / 'images'
            cache_dir = root / 'cache'
            img_dir.mkdir(parents=True)
            cache_dir.mkdir(parents=True)
            rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
            Image.fromarray(rgb).save(img_dir / 'tile.png')
            inst = np.zeros((64, 64), dtype=np.int32)
            inst[8:28, 8:28] = 1
            inst[36:56, 36:56] = 2
            np.savez(cache_dir / 'tile.npz', instances=inst, valid=np.ones((64, 64), dtype=np.uint8), centers=np.array([[18, 18], [46, 46]]))
            records = [{'image': 'images/tile.png', 'cache_file': 'tile.npz', 'group': 'g0'} for _ in range(100)]
            (cache_dir / 'manifest.json').write_text(json.dumps({'splits': {'train': records, 'validation': []}}), encoding='utf-8')

            settings = {'seed': 20261203, 'validation_seed': 20261980, 'patch_size': 64, 'train_crops_per_image': 2, 'validation_crops_per_image': 1}
            ds = DualTierMixedTrainEpisodes(
                cache=cache_dir,
                project_root=root,
                settings=settings,
                corrupt_severe_fn=corrupt_severe_fn,
                epoch=0,
                clean_prob=0.20,
                mild85_prob=0.80,
                severe_prob=0.0,
                return_center_target=True,
            )
            counts_by_tier = {'clean': 0, 'mild85': 0, 'severe': 0}
            for i in range(len(ds)):
                it = ds[i]
                meta = json.loads(it['source'])
                counts_by_tier[meta['severity']] += 1
                self.assertIn('center_target', it)
            total = len(ds)
            self.assertAlmostEqual(counts_by_tier['clean'] / total, 0.20, places=5)
            self.assertAlmostEqual(counts_by_tier['mild85'] / total, 0.80, places=5)
            self.assertEqual(counts_by_tier['severe'], 0)

    def test_external_dataset_loader_excludes_dot_underscore(self):
        from data import corrupt_input as corrupt_severe_fn

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'WHU'
            (root / 'test' / 'Image').mkdir(parents=True)
            (root / 'test' / 'Mask').mkdir(parents=True)
            img = np.full((64, 64, 3), 120, dtype=np.uint8)
            msk = np.zeros((64, 64), dtype=np.uint8)
            msk[16:48, 16:48] = 255
            Image.fromarray(img).save(root / 'test' / 'Image' / 'sample1.png')
            Image.fromarray(msk).save(root / 'test' / 'Mask' / 'sample1.png')
            # 写入 ExFAT 幽灵文件验证会被排除
            (root / 'test' / 'Image' / '._sample1.png').write_bytes(b'bad')

            ds_sev = ExternalRoofEvalDataset('whu', root, corrupt_severe_fn, severity='severe', max_samples=10)
            ds_m85 = ExternalRoofEvalDataset('whu', root, corrupt_severe_fn, severity='mild85', max_samples=10)
            self.assertEqual(len(ds_sev), 5)  # 4 corrupt modes + clean
            self.assertEqual(len(ds_m85), 5)
            item = ds_m85[0]
            self.assertEqual(item['rgb'].shape, (3, 64, 64))
            self.assertEqual(item['initial'].shape, (1, 64, 64))


if __name__ == '__main__':
    unittest.main()
