"""Catalog copied reports and compare immutable evidence with read-only workstation hashes."""
from pathlib import Path
import hashlib
import json
import subprocess
from datetime import datetime, timezone

ROOT = Path('/Volumes/zhengliangl/architecture')
OUT = ROOT / '纠错/分析/双线深审_20261204'
EVIDENCE = OUT / 'remote_evidence'
rows = []
files = []
for p in sorted(EVIDENCE.rglob('*')):
    if not p.is_file() or p.name.startswith('._') or p.name == '.DS_Store':
        continue
    if p.suffix not in ('.py', '.sh', '.json', '.jsonl'):
        continue
    rel = str(p.relative_to(EVIDENCE))
    files.append({'path': rel, 'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    if p.name != 'final_report.json':
        continue
    d = json.loads(p.read_text())
    for key, g in d.items():
        if not key.startswith('audit_1024_') or not isinstance(g, dict):
            continue
        rows.append({'source': rel, 'model': d.get('run_name'), 'evaluation': key,
            'input_iou': g.get('initial_corrupted_macro_iou'),
            'output_iou': g.get('final_corrupted_macro_iou'),
            'first_round_iou': g.get('round1_corrupted_macro_iou'),
            'clean_iou': g.get('clean_iou'), 'rgb_iou': g.get('rgb_only_iou'),
            'shift_iou': g.get('by_mode', {}).get('shift', {}).get('final_iou'),
            'missing_iou': g.get('by_mode', {}).get('missing', {}).get('final_iou'),
            'net_errors_removed': g.get('corrupted_net_errors_removed'),
            'parameters': d.get('total_parameters'), 'latency': d.get('latency_1024_bf16')})

# Histories may be changing during training. Only compare code and final reports.
check = [f for f in files if '/code/' in f['path'] or f['path'].endswith('/final_report.json')]
remote_script = '''import hashlib,json,pathlib,sys
root=pathlib.Path('/home/sxzx409/roof_correction')
paths=json.loads(sys.argv[1])
out={}
for r in paths:
 p=root/r
 out[r]=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
print(json.dumps(out))
'''
import shlex
command = 'python3 -c ' + shlex.quote(remote_script) + ' ' + shlex.quote(json.dumps([f['path'] for f in check]))
ret = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'sxzx', command], capture_output=True, text=True, check=True)
remote = json.loads(ret.stdout)
comparisons = [{'path': f['path'], 'local_sha256': f['sha256'], 'remote_sha256': remote[f['path']], 'match': f['sha256'] == remote[f['path']]} for f in check]
assert all(x['match'] for x in comparisons), 'Copied evidence changed; inspect before claiming hash match'
result = {'snapshot_checked_at_utc': datetime.now(timezone.utc).isoformat(),
    'scope': 'Copied files; report values are not newly recomputed predictions. Source snapshot is current filesystem content, not proof of checkpoint training-time content.',
    'files': files, 'remote_hash_comparison': comparisons, 'reported_scores': rows}
(OUT / 'evidence_catalog.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps({'catalogued_files': len(files), 'completed_reports': sum(f['path'].endswith('/final_report.json') for f in files), 'remote_hashes_matched':len(comparisons), 'score_rows':len(rows)}, ensure_ascii=False))
