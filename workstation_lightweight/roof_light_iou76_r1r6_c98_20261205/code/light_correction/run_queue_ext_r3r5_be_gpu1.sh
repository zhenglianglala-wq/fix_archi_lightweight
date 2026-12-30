#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

BASE="/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205"
CACHE="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1"
MANIFEST="/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json"
PY="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python"
export VMAMBA_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models"
export CC="/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc"
export PYTHONPATH="$BASE/code:${PYTHONPATH:-}"

echo "=== [EXT QUEUE WAIT] 等待当前 GPU 1 队列结束后接力 ($(date)) ==="
while pgrep -f "run_queue_branches_v2_gpu[1]\.sh" >/dev/null 2>&1; do
  sleep 30
done
echo "=== [EXT QUEUE START] Branch E (min10/p5) -> R3-ext60 -> R4-ext60 -> R5-ext60 ($(date)) ==="

# 1. Branch E 继续训（下限10轮，早停5轮，上限30轮）
if [ ! -f "$BASE/runs/branch_e_triage_zoom_99_v2_3ds_ext/final_report.json" ]; then
  echo ">>> [EXT 1/4] branch_e_triage_zoom_99_v2_3ds_ext started at $(date)"
  ENS="$BASE/runs/r6_champion_3ds_train,$BASE/runs/branch_a_inst_poly_v2_3ds,$BASE/runs/branch_b_prompt_sam_v2_3ds,$BASE/runs/branch_d_phys3d_distill_v2_3ds"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch e \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/resolved_configs/branch_e_ext_min10_p5.json" \
    --multi-data-manifest "$MANIFEST" \
    --ensemble-runs "$ENS" \
    --run-name branch_e_triage_zoom_99_v2_3ds_ext \
    > "$BASE/logs/branch_e_triage_zoom_99_v2_3ds_ext.log" 2>&1
  echo ">>> [EXT 1/4 DONE] branch_e_triage_zoom_99_v2_3ds_ext finished at $(date)"
fi

# 2-4. R3 / R4 / R5 从已有 best_stage1_proposal.pt 续训（上限60轮，早停6轮）
for PAIR in \
  "r3_plus_shiftwarp:r3_plus_shiftwarp_ext60" \
  "r4_plus_o1v2:r4_plus_o1v2_ext60" \
  "r5_plus_o2fg:r5_plus_o2fg_ext60"; do
  SRC="${PAIR%%:*}"
  DST="${PAIR##*:}"
  if [ -f "$BASE/runs/$DST/final_report.json" ]; then
    continue
  fi
  CKPT="$BASE/runs/$SRC/best_stage1_proposal.pt"
  [ ! -f "$CKPT" ] && CKPT="$BASE/runs/$SRC/best.pt"
  echo ">>> [EXT] $DST (resume from $SRC) started at $(date)"
  "$PY" "$BASE/code/light_correction/train_lite.py" \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/resolved_configs/${DST}.json" \
    --multi-data-manifest "$MANIFEST" \
    --checkpoint "$CKPT" \
    --input-mode mild85 \
    --run-name "$DST" \
    > "$BASE/logs/${DST}.log" 2>&1
  echo ">>> [EXT DONE] $DST finished at $(date)"
done

echo "=== [EXT QUEUE ALL DONE] $(date) ==="
