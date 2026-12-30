"""Replay native BONAI audit corruptions and join denominators to original reports."""
from collections import Counter
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE.parent / 'remote_evidence'
SOURCES = HERE / '工作站报告'
PROJECT = HERE.parents[3]
LINES = {
    'light': SNAP / 'lightweight/roof_light_iou76_v1v6_20261203',
    'accuracy': SNAP / 'accuracy/roof_overlock_dino_mid76_20261203',
}


def load_generator(line):
    path = LINES[line] / 'code/light_correction/mild_corrupt.py'
    spec = importlib.util.spec_from_file_location('corruption_' + line, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_cache():
    with tarfile.open(SOURCES / 'native_validation.tar.gz', 'r|gz') as archive:
        files = {entry.name: archive.extractfile(entry).read() for entry in archive if entry.isfile()}
    return json.loads(files.pop('manifest.json')), files


def read(path):
    return json.loads(path.read_bytes())


def run(line, manifest, files):
    mod = load_generator(line)
    latest_file = 'v3_dual_shift' if line == 'light' else 'e5_h1_detail'
    config = read(SOURCES / (latest_file[:2] + '_config.json'))
    previous = 'v2_lite_vmamba' if line == 'light' else 'e4_o3_proto'
    partition = read(LINES[line] / 'runs' / previous / 'partition.json')
    audit = set(partition['audit_groups']) - set(config['excluded_groups'])
    totals = {mode: Counter() for mode in mod.MODES}
    fingerprints = {}
    for i, record in enumerate(manifest['splits']['validation']):
        if record['group'] not in audit:
            continue
        content = files[record['cache_file']]
        assert hashlib.sha256(content).hexdigest() == record['cache_sha256']
        with np.load(io.BytesIO(content)) as item:
            ids = item['instances']
            valid = item['valid'].astype(bool)
        assert ids.shape == (1024, 1024) and config['native_eval_size'] == 1024
        roof = ids > 0
        for idx, mode in enumerate(mod.MODES):
            seed = config['seed'] + 777 + i * 1009 + 9000001 + idx * 101
            prob, events = mod.corrupt_mild_85(ids, valid, np.random.default_rng(seed), mode)
            prior = prob >= 0.5
            fingerprints[(record['image'], mode)] = hashlib.sha256(np.packbits(prior).tobytes()).digest()
            acc = totals[mode]
            acc['images'] += 1
            acc['tp'] += int(np.count_nonzero(roof & prior & valid))
            acc['fp'] += int(np.count_nonzero(~roof & prior & valid))
            acc['fn'] += int(np.count_nonzero(roof & ~prior & valid))
            acc['deleted_events'] += sum(e['action'] == 'missing' for e in events)
            acc['fallback_images'] += int(any('fallback' in e['action'] for e in events))
    reports = [p for p in sorted((LINES[line] / 'runs').glob('*/final_report.json')) if not p.parent.name.startswith('v0')]
    reports.append(SOURCES / (latest_file + '.json'))
    stats = {}
    for path in reports:
        report = read(path)
        name = report['run_name']
        result = report['audit_1024_mild85_gated']
        stats[name] = {}
        for mode, c in totals.items():
            m = result['by_mode'][mode]
            errors = c['fp'] + c['fn']
            assert abs(m['initial_iou'] - c['tp'] / (c['tp'] + errors)) <= 5.01e-7, (name, mode, c, m)
            r, d = m['repaired_pixels'], m['damaged_pixels']
            assert m['net_errors_removed'] == r - d
            stats[name][mode] = {'repaired_over_initial_error': r/errors, 'net_removed_over_initial_error': (r-d)/errors}
    return {'initial_counts': totals, 'model_report_join': stats}, fingerprints


if __name__ == '__main__':
    manifest, files = read_cache()
    source_matches = {}
    for name, digest in manifest['source_hashes'].items():
        source_matches[name] = hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() == digest
    assert all(source_matches.values())
    result = {'manifest_local_source_match': source_matches}
    hashes = {}
    for line in LINES:
        result[line], hashes[line] = run(line, manifest, files)
    assert hashes['light'].keys() == hashes['accuracy'].keys()
    result['identical_prior_masks_by_mode'] = {
        mode: sum(h == hashes['accuracy'][k] for k, h in hashes['light'].items() if k[1] == mode)
        for mode in result['light']['initial_counts']
    }
    (HERE / '输入重放与错误恢复.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    for line in LINES:
        print(line, result[line]['initial_counts'], result[line]['model_report_join'])
    print(result['identical_prior_masks_by_mode'])
