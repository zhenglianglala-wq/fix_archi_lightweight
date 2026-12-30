"""对原始源码的隔离协议复现；仅写本报告目录，不改训练源码/数据。"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CODE = ROOT / '纠错/代码'
sys.path.insert(0, str(CODE))
from light_correction.multi_dataset import ImageMaskRoofEpisodes, prepare_whu_inria
from light_correction.mild_corrupt import corrupt_mild_85
from overlock_dino_correction.datasets_multi import ExternalRoofEvalDataset


def main_nodes(path):
    tree = ast.parse(path.read_text())
    return next(x.body for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'main')


results = {}
# 原训练脚本真实 argparse 定义 + 队列实际提供的参数集合。
acc_path = CODE / 'overlock_dino_correction/train_overlock_dino.py'
nodes = main_nodes(acc_path)
parser_nodes = []
for node in nodes:
    parser_nodes.append(node)
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'args' for t in node.targets):
        break
queue = (CODE / 'overlock_dino_correction/run_queue_gpu0.sh').read_text()
invocation = queue[queue.index('  "${PYTHON_BIN}" -u'):queue.index('  RC=$?')]
flags = re.findall(r'--[a-z0-9-]+', invocation)
argv = ['protocol_audit']
for flag in flags:
    argv.extend([flag, 'audit_placeholder'])
saved_argv = sys.argv
sys.argv = argv
ns = {'argparse': argparse}
exec(compile(ast.Module(body=parser_nodes, type_ignores=[]), str(acc_path), 'exec'), ns)
sys.argv = saved_argv
args = ns['args']
assert args.whu_root is None and args.inria_root is None
results['accuracy_queue_missing_external_args'] = {'actual_flags': flags, 'parsed_whu_root': args.whu_root, 'parsed_inria_root': args.inria_root}

# 小型真实文件通过两个原始数据加载器，证明 WHU 分集和连通域口径不同。
tmp = OUT / 'synthetic_protocol_fixture'
for split, name in [('val', 'only_val.png'), ('test', 'only_test.png')]:
    for leaf in ['Image', 'Mask']:
        (tmp / 'WHU' / split / leaf).mkdir(parents=True, exist_ok=True)
    fg = np.zeros((48, 48), np.uint8)
    fg[4:20, 4:20] = 255
    fg[20:36, 20:36] = 255  # 仅对角接触
    Image.fromarray(np.zeros((48, 48, 3), np.uint8)).save(tmp / 'WHU' / split / 'Image' / name)
    Image.fromarray(fg).save(tmp / 'WHU' / split / 'Mask' / name)
fixture_manifest = tmp / 'prepared/whu_inria_eval_manifest.json'
if fixture_manifest.exists():
    fixture_manifest.unlink()
try:
    manifest = prepare_whu_inria(tmp, tmp / 'prepared', whu_val_limit=1)
except Exception as exc:
    results['prepare_manifest_metadata_failure'] = {'type': type(exc).__name__, 'message': str(exc)}
    # 原报错已保留；后续独立口径核验仅临时过滤系统元数据。
    original_glob = Path.glob
    def filtered_glob(self, pattern):
        return (p for p in original_glob(self, pattern) if not p.name.startswith('._') and p.name != '.DS_Store')
    Path.glob = filtered_glob
    try:
        manifest = prepare_whu_inria(tmp, tmp / 'prepared', whu_val_limit=1)
    finally:
        Path.glob = original_glob
seen_light, seen_accuracy = [], []

def make_recorder(bucket):
    def record(instances, valid, rng, mode):
        bucket.append(int(instances.max()))
        return (instances > 0).astype(np.float32), []
    return record

ld = ImageMaskRoofEpisodes(manifest['whu_val'], make_recorder(seen_light), training=False, severity='severe')
ad = ExternalRoofEvalDataset('whu', tmp / 'WHU', make_recorder(seen_accuracy), severity='severe', max_samples=1)
ls, ac = ld[0], ad[0]
assert seen_light == [1] and seen_accuracy == [2]
results['cross_line_external_protocol_difference'] = {'light_source': json.loads(ls['source']), 'accuracy_source': json.loads(ac['source']), 'light_instance_count': seen_light[0], 'accuracy_instance_count': seen_accuracy[0]}

# 执行两个 main 中未经修改的检查点加载语句，验证显式 --checkpoint 被 run_dir/best.pt 覆盖。
results['explicit_checkpoint_overridden'] = {}
for line, filename in [('light', 'light_correction/train_lite.py'), ('accuracy', 'overlock_dino_correction/train_overlock_dino.py')]:
    path = CODE / filename
    body = main_nodes(path)
    explicit_if = next(n for n in body if isinstance(n, ast.If) and ast.unparse(n.test) == 'args.checkpoint')
    best_idx = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'best_ckpt' for t in n.targets))
    work = tmp / line
    work.mkdir(parents=True, exist_ok=True)
    requested = work / 'requested.pt'
    torch.save({'model': 'REQUESTED_WEIGHTS'}, requested)
    torch.save({'model': 'STALE_BEST_WEIGHTS'}, work / 'best.pt')
    class Dummy:
        def __init__(self): self.loaded = []
        def load_state_dict(self, value, strict): self.loaded.append(value)
    model = Dummy()
    env = {'args': SimpleNamespace(checkpoint=str(requested)), 'torch': torch, 'model': model, 'run_dir': work}
    execute = [explicit_if, body[best_idx], body[best_idx + 1]]
    exec(compile(ast.Module(body=execute, type_ignores=[]), str(path), 'exec'), env)
    assert model.loaded == ['REQUESTED_WEIGHTS', 'STALE_BEST_WEIGHTS']
    results['explicit_checkpoint_overridden'][line] = model.loaded

# 名称“85%”不表示逐样本难度约束：单栋漏标必然输入交并比0。
instances = np.zeros((48, 48), np.int32)
instances[8:40, 8:40] = 1
prior, events = corrupt_mild_85(instances, np.ones_like(instances, bool), np.random.default_rng(1), 'missing')
assert prior.sum() == 0
results['mild85_single_instance_missing_input_iou'] = 0.0

# 公共像素/边界计数：仅更改无效区不应产生修好/改坏或边界误差。
sys.path.insert(0, str(CODE / 'region_guard'))
from legacy import counts
ref = np.zeros((40, 40), bool)
ref[8:32, 8:32] = True
valid = np.ones((40, 40), bool)
valid[14:26, 14:26] = False
pred = ref.copy()
pred[~valid] = ~pred[~valid]
unchanged_counts = counts(ref, ref, ref, valid)
ignored_counts = counts(ref, pred, ref, valid)
assert unchanged_counts == ignored_counts
results['ignored_region_pixel_and_boundary_counts_invariant'] = True
out = OUT / 'protocol_reproduction.json'
out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(results, ensure_ascii=False, indent=2))

# 当前工作站76档报告和运行源码的可复算协议摘要。
remote = OUT / 'remote_evidence'
remote_results = {'reports': [], 'corrupt_functions': {}}
for line, directory in [('lightweight', 'roof_light_iou76_v1v6_20261203'), ('accuracy', 'roof_overlock_dino_mid76_20261203')]:
    base = remote / line / directory
    cp = base / 'code/light_correction/mild_corrupt.py'
    if cp.exists():
        function = next(n for n in ast.parse(cp.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'corrupt_mild_85')
        remote_results['corrupt_functions'][line] = {'source': str(cp.relative_to(OUT)), 'sha256': hashlib.sha256(ast.dump(function).encode()).hexdigest()}
    for p in sorted((base / 'runs').glob('*/final_report.json')):
        d = json.loads(p.read_text())
        b = d['audit_1024_mild85_gated']
        row = {'line': line, 'run': p.parent.name, 'input_iou': b['initial_corrupted_macro_iou'], 'output_iou': b['final_corrupted_macro_iou'], 'clean_iou': b['clean_iou'], 'audit_clean_pass': b['clean_iou'] >= 0.99, 'calibration_clean_pass': d.get('clean_threshold_met_on_calib'), 'whu_present': bool(d.get('external_whu_512') or d.get('audit_whu_512_mild85_gated')), 'inria_present': bool(d.get('external_inria_1024') or d.get('audit_inria_1024_mild85_gated')), 'report_sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
        partition = p.parent / 'partition.json'
        if partition.exists():
            part = json.loads(partition.read_text())
            row['partition_digest'] = hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest()
            row['calibration_groups'] = len(part['calibration_groups'])
            row['audit_groups'] = len(part['audit_groups'])
        remote_results['reports'].append(row)
if remote_results['reports']:
    (OUT / 'remote_protocol_reproduction.json').write_text(json.dumps(remote_results, ensure_ascii=False, indent=2) + '\n')
    print('remote_reports_checked:', len(remote_results['reports']))
