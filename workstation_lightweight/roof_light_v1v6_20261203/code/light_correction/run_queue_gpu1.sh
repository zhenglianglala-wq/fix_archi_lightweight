#!/usr/bin/env bash
# 严格单卡 GPU 1 排队训练脚本：3 数据集（BONAI + WHU + Inria）× 双档输入交并比（重度 ~54.5% + 轻中度 ~85%）
# 排队顺序：预处理WHU/Inria -> V0三库参考补测 -> V1 -> V2 -> V3 -> V4 -> V5 -> V6
# 严禁占用 GPU 0 或启用双卡！
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

BASE="${BASE:-/home/sxzx409/roof_correction/lightweight/roof_light_v1v6_20261203}"
CACHE="${CACHE:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1}"
DS_ROOT="${DS_ROOT:-/home/sxzx409/roof_datasets_20261202}"
MULTI_DIR="${MULTI_DIR:-$DS_ROOT/prepared_whu_inria_eval}"
MANIFEST="$MULTI_DIR/whu_inria_eval_manifest.json"
PY="${PY:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python}"
PRETRAINED="${PRETRAINED:-/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth}"
V0_CKPT="${V0_CKPT:-/home/sxzx409/roof_backbone2025_20261202/runs/b2_vmamba_t_w2e2/best.pt}"
V0_REP="${V0_REP:-/home/sxzx409/roof_backbone2025_20261202/runs/b2_vmamba_t_w2e2/final_report.json}"

export VMAMBA_VENDOR_DIR="${VMAMBA_VENDOR_DIR:-/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models}"
export CC="${CC:-/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc}"
export PYTHONPATH="$BASE/code:${PYTHONPATH:-}"

mkdir -p "$BASE/logs" "$BASE/runs"

summarize_queue() {
  "$PY" -c "
import json
from pathlib import Path
base = Path('$BASE/runs')
rows = []
for name in ['v0_vmamba_heavy_3ds_ref', 'v1_lite_neck', 'v2_lite_vmamba', 'v3_dual_shift', 'v4_plus_o1', 'v5_plus_o2fg', 'v6_plus_o3']:
    fp = base / name / 'final_report.json'
    if not fp.exists():
        continue
    d = json.loads(fp.read_text(encoding='utf-8'))
    b_sev = d.get('audit_1024_severe_gated') or {}
    b_m85 = d.get('audit_1024_mild85_gated') or {}
    w_sev = d.get('audit_whu_512_severe_gated') or {}
    w_m85 = d.get('audit_whu_512_mild85_gated') or {}
    i_sev = d.get('audit_inria_1024_severe_gated') or {}
    i_m85 = d.get('audit_inria_1024_mild85_gated') or {}
    s3 = d.get('summary_3datasets') or {}
    lat = d.get('latency_1024_bf16') or {}
    bm = b_sev.get('by_mode') or {}
    def pct(v): return round(float(v or 0.0) * 100.0, 2)
    rows.append({
        'run_name': name,
        'params_m': round(d.get('total_parameters', 0) / 1e6, 2),
        'r1_ms': lat.get('round1_median_ms'),
        'r2_ms': lat.get('round2_median_ms'),
        'vram_mib': lat.get('round2_peak_vram_mib'),
        'bonai_sev': pct(b_sev.get('final_corrupted_macro_iou')),
        'bonai_m85': pct(b_m85.get('final_corrupted_macro_iou')),
        'bonai_clean': pct(b_sev.get('clean_iou')),
        'bonai_missing': pct((bm.get('missing') or {}).get('final_iou')),
        'bonai_shift': pct((bm.get('shift') or {}).get('final_iou')),
        'bonai_partial': pct((bm.get('partial') or {}).get('final_iou')),
        'whu_sev': pct(w_sev.get('final_corrupted_macro_iou')),
        'whu_m85': pct(w_m85.get('final_corrupted_macro_iou')),
        'inria_sev': pct(i_sev.get('final_corrupted_macro_iou')),
        'inria_m85': pct(i_m85.get('final_corrupted_macro_iou')),
        '3ds_sev_macro': pct(s3.get('severe_gated_macro_iou')),
        '3ds_m85_macro': pct(s3.get('mild85_gated_macro_iou')),
        '3ds_clean_macro': pct(s3.get('clean_macro_iou')),
        '3ds_rgb_macro': pct(s3.get('rgb_only_macro_iou')),
    })
out = Path('$BASE/queue_summary.json')
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('=== UPDATED 3-DATASET QUEUE SUMMARY ===', len(rows), 'completed', flush=True)
"
}

echo "=== [GPU1 3-DATASET DUAL-TIER QUEUE START] $(date) ==="

# Prep: 一次性准备 WHU + Inria 清单与紧凑 PNG 裁片（已存在则秒过）
if [ ! -f "$MANIFEST" ]; then
  echo ">>> [Prep] Preparing WHU + Inria manifest and compact crops..."
  "$PY" -m light_correction.multi_dataset --dataset-root "$DS_ROOT" --out-dir "$MULTI_DIR" \
    > "$BASE/logs/prepare_whu_inria.log" 2>&1
  echo ">>> [Prep DONE] $MANIFEST"
fi

# Step 0: 仅推理补测重型 V0 在 3 数据集 × 双档下的零样本参考成绩与 3090 延迟
if [ ! -f "$BASE/runs/v0_vmamba_heavy_3ds_ref/final_report.json" ]; then
  echo ">>> [Step 0/6] Eval Legacy V0 on 3 datasets x dual-tier + latency (GPU 1)..."
  "$PY" "$BASE/code/light_correction/train_lite.py" \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/v1_lite_neck.json" \
    --multi-data-manifest "$MANIFEST" \
    --checkpoint "$V0_CKPT" \
    --legacy-report "$V0_REP" \
    --run-name v0_vmamba_heavy_3ds_ref \
    --eval-legacy-v0 \
    > "$BASE/logs/v0_vmamba_heavy_3ds_ref.log" 2>&1
  summarize_queue
fi

# Step 1-6: 严格单卡 GPU 1 排队训练 V1 -> V6（全部 3 数据集 × 双难度混合训练 + 3 数据集 × 双档审核）
QUEUE=(
  "v1_lite_neck"
  "v2_lite_vmamba"
  "v3_dual_shift"
  "v4_plus_o1"
  "v5_plus_o2fg"
  "v6_plus_o3"
)

for RUN in "${QUEUE[@]}"; do
  if [ -f "$BASE/runs/$RUN/final_report.json" ]; then
    echo ">>> [SKIP DONE] $RUN"
    continue
  fi
  echo ">>> [TRAIN GPU1 3-DS] $RUN started at $(date)"
  "$PY" "$BASE/code/light_correction/train_lite.py" \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/${RUN}.json" \
    --multi-data-manifest "$MANIFEST" \
    --pretrained-file "$PRETRAINED" \
    --run-name "$RUN" \
    > "$BASE/logs/${RUN}.log" 2>&1
  echo ">>> [DONE GPU1 3-DS] $RUN finished at $(date)"
  summarize_queue
done

echo "=== [GPU1 3-DATASET QUEUE ALL DONE] $(date) ==="
