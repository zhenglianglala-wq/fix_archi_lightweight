#!/usr/bin/env bash
# GPU 1 新一代矿脉 1 + 矿脉 2 完整改进架构串行队列（原生 BONAI 1024×1024，严格仅用 GPU 1，严禁触碰 GPU 0）：
#   - M1: m1_rigid_sofa_posneg_cascade  (~13.0M, 2级刚体4D+OMAF+SOFA+精确向量监督 + 同图正负概念原型 + s16 FFT + UnfoldCRF)
#   - M2: m2_geco_ode_decoupled_cascade (~14.3M, Pass1无抑制GeCo密集查询发现 + 2步DragRoof ODE刚体对齐 + Pass2核验级联 + UnfoldCRF)
# 均严格 < 20.0M、零蒸馏零教师、原生 BONAI 1024、clean 校准门限 98.3% (审核 >= 98.0%)、下限 12 轮/早停 6 轮/上限 80 轮。
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"

BASE="/home/sxzx409/roof_correction/lightweight"
SUITE_ROOT="${SUITE_ROOT:-$BASE/omni_v1v2_bonai1024_20261221}"
CODE_DIR="$SUITE_ROOT/code"
LIGHT_CODE="$BASE/roof_light_iou76_r1r6_c98_20261205/code"
BONAI_WS="${BONAI_WS:-/home/sxzx409/roof_datasets_20261202/bonai_workspace}"
CACHE="${CACHE:-$BONAI_WS/prepared/native_full_v1}"
PHYS3D_DIR="$BASE/roof_light_iou76_r1r6_c98_20261205/phys3d_cache"
PRETRAINED_HRNET_W32="/home/sxzx409/.cache/torch/hub/checkpoints/hrnetv2_w32-dc9eeb4f.pth"
PY="${PY:-/home/sxzx409/miniconda3/envs/cugmine/bin/python}"
WAIT_PID="${WAIT_PID:-}"

export ROOF_PROJECT_ROOT="$BONAI_WS"
export PYTHONPATH="$CODE_DIR:$CODE_DIR/omni_v1v2:$CODE_DIR/early_cascade_x:$CODE_DIR/shared_eval:$BONAI_WS/纠错/代码/region_guard:$BONAI_WS/纠错/代码/iterative_correction:$LIGHT_CODE:$LIGHT_CODE/light_correction:${PYTHONPATH:-}"
mkdir -p "$SUITE_ROOT/logs" "$SUITE_ROOT/runs"

while [[ ! -f "$CACHE/manifest.json" ]]; do
  echo ">>> [GPU1 Omni-V1V2 Queue] Waiting for BONAI cache manifest: $CACHE/manifest.json ($(date))"
  sleep 15
done
echo ">>> [GPU1 Omni-V1V2 Queue] BONAI native_full_v1 cache ready! ($(date))"

if [ -n "$WAIT_PID" ]; then
  echo ">>> [GPU1 Omni-V1V2 Queue] Waiting for PID $WAIT_PID... ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 15
  done
  echo ">>> [GPU1 Omni-V1V2 Queue] PID $WAIT_PID exited at $(date), starting M1 & M2!"
fi

run_with_bs_fallback() {
  local name="$1"
  local bs_list="$2"
  local eval_bs="$3"
  shift 3
  if [ -f "$SUITE_ROOT/runs/$name/final_report.json" ]; then
    echo ">>> [SKIP $name] final_report.json exists ($(date))"
    return 0
  fi
  local ok=0
  for bs1024 in $bs_list; do
    echo ">>> [START $name] bs_1024=$bs1024 ($(date))"
    if "$@" --bs-1024 "$bs1024" --eval-batch-1024 "$eval_bs" \
        > "$SUITE_ROOT/logs/${name}.log" 2>&1; then
      ok=1
      break
    else
      rc=$?
      if grep -qi "out of memory\|CUDA out of memory" "$SUITE_ROOT/logs/${name}.log" 2>/dev/null; then
        echo ">>> [OOM RETRY $name] bs_1024=$bs1024 OOM (rc=$rc), retrying smaller batch ($(date))"
        rm -f "$SUITE_ROOT/runs/$name/history.jsonl" "$SUITE_ROOT/runs/$name/best.pt"
        continue
      else
        echo ">>> [FAIL $name] non-OOM exit rc=$rc (see $SUITE_ROOT/logs/${name}.log)"
        return "$rc"
      fi
    fi
  done
  if [ "$ok" -ne 1 ]; then
    echo ">>> [FAIL $name] exhausted all batch sizes: $bs_list"
    return 1
  fi
  echo ">>> [DONE $name] ($(date))"
}

# 0. GPU 1 BF16 实机冒烟核验（含真实 BONAI 缓存 + return_shift_target + phys3d + W32 预训练切片）
echo ">>> [SMOKE] Running GPU1 BF16 smoke check for m1 & m2 ($(date))"
for v in m1 m2; do
  "$PY" "$CODE_DIR/omni_v1v2/train_omni.py" \
    --variant "$v" \
    --work-root "$SUITE_ROOT/smoke_tmp" \
    --cache "$CACHE" \
    --project-root "$BONAI_WS" \
    --phys3d-dir "$PHYS3D_DIR" \
    --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
    --run-name "smoke_${v}" \
    --functional-test \
    > "$SUITE_ROOT/logs/smoke_${v}.log" 2>&1
  echo ">>> [SMOKE PASS] $v ($(date))"
done
rm -rf "$SUITE_ROOT/smoke_tmp"

# 1. M1: Rigid-SOFA Dual-Prototype Verify-Cascade (~12.17M)
run_with_bs_fallback "m1_rigid_sofa_posneg_cascade" "4 2 1" 2 \
  "$PY" "$CODE_DIR/omni_v1v2/train_omni.py" \
  --variant m1 \
  --work-root "$SUITE_ROOT" \
  --cache "$CACHE" \
  --project-root "$BONAI_WS" \
  --phys3d-dir "$PHYS3D_DIR" \
  --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
  --run-name "m1_rigid_sofa_posneg_cascade" \
  --lr 1.5e-4 --ema-decay 0.995 --min-epochs 12 --patience 6 --max-epochs 80 --clean-min-calib 0.983

# 2. M2: GeCo Dense-Query + 2-Step DragRoof ODE Decoupled Cascade (~12.51M)
run_with_bs_fallback "m2_geco_ode_decoupled_cascade" "4 2 1" 2 \
  "$PY" "$CODE_DIR/omni_v1v2/train_omni.py" \
  --variant m2 \
  --work-root "$SUITE_ROOT" \
  --cache "$CACHE" \
  --project-root "$BONAI_WS" \
  --phys3d-dir "$PHYS3D_DIR" \
  --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
  --run-name "m2_geco_ode_decoupled_cascade" \
  --lr 1.5e-4 --ema-decay 0.995 --min-epochs 12 --patience 6 --max-epochs 80 --clean-min-calib 0.983

echo ">>> [ALL DONE] Omni M1 & M2 completed at $(date)!"
