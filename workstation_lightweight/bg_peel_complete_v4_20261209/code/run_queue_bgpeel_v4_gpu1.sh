#!/usr/bin/env bash
# GPU 1 第三波接力：用户原创“完整三阶段闭环软背景剥离”实验（BgPeel-V4，<20.0M，零蒸馏、零教师、原生多尺寸 1024+512）
# 严格等待前序 GPU 1 队列进程 (WAIT_PID，支持同时监控 PID 3189458 与 3193655) 全部退出后自动启动，绝不触碰 GPU 0！
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

WORK_ROOT="${WORK_ROOT:-/home/sxzx409/roof_correction/lightweight/bg_peel_complete_v4_20261209}"
LIGHT_CODE="/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205/code"
CACHE="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1"
MANIFEST="/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json"
PHYS3D_DIR="/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205/phys3d_cache"
PRETRAINED="/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth"
PY="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python"
WAIT_PIDS="${WAIT_PIDS:-3189458 3193655}"

export VMAMBA_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models"
export CC="/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc"
export PYTHONPATH="$WORK_ROOT/code:$LIGHT_CODE:$LIGHT_CODE/light_correction:${PYTHONPATH:-}"

mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/runs"
SCRIPT="$WORK_ROOT/code/train_bgpeel_v4.py"

if [ -n "$WAIT_PIDS" ]; then
  echo ">>> [BgPeel-V4 Relay] Waiting for GPU1 predecessor PIDs ($WAIT_PIDS) to finish... ($(date))"
  while true; do
    any_alive=0
    for pid in $WAIT_PIDS; do
      if kill -0 "$pid" 2>/dev/null; then
        any_alive=1
      fi
    done
    if [ "$any_alive" -eq 0 ]; then
      break
    fi
    sleep 15
  done
  echo ">>> [BgPeel-V4 Relay] All predecessor PIDs ($WAIT_PIDS) exited at $(date), starting BgPeel-V4 (<20M)!"
fi

echo ">>> [BgPeel-V4] Running GPU1 BF16 smoke check..."
"$PY" "$SCRIPT" \
  --variant bgpeel_complete \
  --work-root "$WORK_ROOT" \
  --cache "$CACHE" \
  --multi-data-manifest "$MANIFEST" \
  --phys3d-dir "$PHYS3D_DIR" \
  --pretrained-file "$PRETRAINED" \
  --vendor-dir "$VMAMBA_VENDOR_DIR" \
  --run-name "_smoke_bgpeel_complete" \
  --functional-test > "$WORK_ROOT/logs/_smoke_bgpeel_complete.log" 2>&1
rm -rf "$WORK_ROOT/runs/_smoke_bgpeel_complete" "$WORK_ROOT/logs/_smoke_bgpeel_complete.log"
echo ">>> [SMOKE PASS] bgpeel_complete ($(date))"

RUN_NAME="bgpeel_v4_complete_3ds"
if [ -f "$WORK_ROOT/runs/$RUN_NAME/final_report.json" ]; then
  echo ">>> [SKIP $RUN_NAME] final_report.json already exists ($(date))"
  exit 0
fi

echo "=== [START $RUN_NAME] $(date) ==="
"$PY" "$SCRIPT" \
  --variant bgpeel_complete \
  --work-root "$WORK_ROOT" \
  --cache "$CACHE" \
  --multi-data-manifest "$MANIFEST" \
  --phys3d-dir "$PHYS3D_DIR" \
  --pretrained-file "$PRETRAINED" \
  --vendor-dir "$VMAMBA_VENDOR_DIR" \
  --run-name "$RUN_NAME" \
  --bs-1024 4 \
  --bs-512 16 \
  --eff-batch 16 \
  --eval-batch-1024 4 \
  --eval-batch-512 16 \
  --lr 1.5e-4 \
  --stage0-rgb-epochs 6 \
  --min-epochs 10 \
  --patience 5 \
  --max-epochs 60 \
  --clean-min-calib 0.986 \
  > "$WORK_ROOT/logs/${RUN_NAME}.log" 2>&1
echo "=== [DONE $RUN_NAME] $(date) ==="
