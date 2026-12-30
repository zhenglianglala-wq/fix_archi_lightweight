#!/usr/bin/env bash
# 只读查询 GPU 0 高精度 OverLoCK-T + DINOv3-ViT-S/16 纯 ~85% 输入交并比 (E1-E6) 排队进度与三数据集汇总（严禁修改远端状态或触碰 GPU 1）
set -euo pipefail

BASE="/home/sxzx409/roof_correction/accuracy/roof_overlock_dino_mild85_20261203"

ssh -o BatchMode=yes -o ConnectTimeout=8 sxzx "
echo '=== 1. GPU 状态 ==='
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

echo ''
echo '=== 2. GPU 0 队列进程 ==='
ps -ef | grep -E 'run_queue_gpu0|overlock_dino_correction/train_overlock_dino.py' | grep -v grep | head -n 8 || echo '无运行中进程'

echo ''
echo '=== 3. 总控日志 (最新 12 行) ==='
tail -n 12 '$BASE/logs/queue_gpu0.log' 2>/dev/null || echo '暂无总控日志'

echo ''
echo '=== 4. 当前活跃任务日志 (最新 12 行) ==='
LATEST=\$(ls -t '$BASE/logs/'e*.log 2>/dev/null | head -n 1 || true)
if [ -n \"\$LATEST\" ]; then
  echo \"[文件] \$LATEST\"
  tail -n 12 \"\$LATEST\"
else
  echo '暂无模型训练日志'
fi

echo ''
echo '=== 5. E1-E6 纯 ~85% 口径进度与三数据集汇总 ==='
python3 - <<'PY'
import json
from pathlib import Path

base = Path('$BASE/runs')
runs = ['e1_overlock_dino', 'e2_o1_birth', 'e3_o2_center', 'e4_o3_proto', 'e5_h1_detail', 'e6_o4_accept']
rows = []
for name in runs:
    rdir = base / name
    rep_p = rdir / 'final_report.json'
    hist_p = rdir / 'history.jsonl'
    if rep_p.exists():
        d = json.loads(rep_p.read_text(encoding='utf-8'))
        lat = d.get('latency_1024_bf16') or {}
        bmn = d.get('audit_1024_mild85_nogate') or {}
        bmg = d.get('audit_1024_mild85_gated') or {}
        bmt = d.get('audit_1024_mild85_r1_nogate_tta4') or {}
        whu = d.get('external_whu_512') or {}
        inr = d.get('external_inria_1024') or {}
        rows.append({
            'run': name,
            'status': 'DONE',
            'params_M': round((d.get('total_parameters', 0)) / 1e6, 2),
            'trainable_M': round((d.get('trainable_parameters', 0)) / 1e6, 2),
            'r1_ms': lat.get('round1_median_ms'),
            'r2_ms': lat.get('round2_median_ms'),
            'vram_mib': lat.get('round2_peak_vram_mib'),
            'bonai_init': bmn.get('initial_corrupted_macro_iou'),
            'bonai_m85_nogate': bmn.get('final_corrupted_macro_iou'),
            'bonai_m85_gated': bmg.get('final_corrupted_macro_iou'),
            'bonai_m85_gain_g_pp': bmg.get('corrupted_gain_pp'),
            'bonai_m85_tta4': bmt.get('final_corrupted_macro_iou'),
            'bonai_miss_ng': (bmn.get('by_mode') or {}).get('missing', {}).get('final_iou'),
            'bonai_miss_g': (bmg.get('by_mode') or {}).get('missing', {}).get('final_iou'),
            'bonai_shift_g': (bmg.get('by_mode') or {}).get('shift', {}).get('final_iou'),
            'bonai_bf1_g': bmg.get('final_corrupted_boundary_f1_2px'),
            'bonai_clean_g': bmg.get('clean_iou'),
            'bonai_rgb': bmn.get('rgb_only_iou'),
            'whu_m85_ng': (whu.get('mild85_nogate') or {}).get('final_corrupted_macro_iou'),
            'whu_m85_g': (whu.get('mild85_gated') or {}).get('final_corrupted_macro_iou'),
            'whu_gain_g_pp': (whu.get('mild85_gated') or {}).get('corrupted_gain_pp'),
            'inria_m85_ng': (inr.get('mild85_nogate') or {}).get('final_corrupted_macro_iou'),
            'inria_m85_g': (inr.get('mild85_gated') or {}).get('final_corrupted_macro_iou'),
            'inria_gain_g_pp': (inr.get('mild85_gated') or {}).get('corrupted_gain_pp'),
            'rule': d.get('selected_rule'),
        })
    elif hist_p.exists():
        lines = [ln for ln in hist_p.read_text(encoding='utf-8').splitlines() if ln.strip()]
        last = json.loads(lines[-1]) if lines else {}
        rows.append({'run': name, 'status': 'RUNNING', 'epochs_logged': len(lines), 'latest': last})
    elif rdir.exists():
        rows.append({'run': name, 'status': 'RUNNING_EPOCH_1'})
    else:
        rows.append({'run': name, 'status': 'PENDING'})
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
"
