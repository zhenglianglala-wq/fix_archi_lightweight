#!/usr/bin/env bash
# GPU 1 Light-V3 四大范式跃迁（Q1–Q4，全系推理参数 < 20.0M，零蒸馏、零教师、原生多尺寸分桶 1024+512）
# 静默等待当前基线+SOTA 队列进程 (WAIT_PID) 结束后自动接力，先跑 4 模型 BF16 烟测再逐个正式训练，零干扰 GPU 0！
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

WORK_ROOT="${WORK_ROOT:-/home/sxzx409/roof_correction/lightweight/light_v3_paradigms_20261209}"
LIGHT_CODE="/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205/code"
CACHE="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1"
MANIFEST="/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json"
PHYS3D_DIR="/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205/phys3d_cache"
PRETRAINED="/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth"
PY="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python"
WAIT_PID="${WAIT_PID:-}"

export VMAMBA_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models"
export CC="/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc"
export PYTHONPATH="$WORK_ROOT/code:$LIGHT_CODE:$LIGHT_CODE/light_correction:${PYTHONPATH:-}"

mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/runs"
SCRIPT="$WORK_ROOT/code/train_v3.py"

if [ -n "$WAIT_PID" ]; then
  echo ">>> [Light-V3 Relay] Waiting for baseline+SOTA queue PID $WAIT_PID to finish... ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 10
  done
  echo ">>> [Light-V3 Relay] PID $WAIT_PID exited at $(date), starting Light-V3 (<20M) queue!"
fi

echo ">>> [Light-V3] Running quick GPU1 BF16 smoke check for Q1-Q4..."
for v in q1_raft_corr q2_hires_geom3d q3_incontext_query q4_trinity_20m; do
  "$PY" "$SCRIPT" \
    --variant "$v" \
    --work-root "$WORK_ROOT" \
    --cache "$CACHE" \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$PHYS3D_DIR" \
    --pretrained-file "$PRETRAINED" \
    --vendor-dir "$VMAMBA_VENDOR_DIR" \
    --run-name "_smoke_${v}" \
    --functional-test > "$WORK_ROOT/logs/_smoke_${v}.log" 2>&1
  rm -rf "$WORK_ROOT/runs/_smoke_${v}" "$WORK_ROOT/logs/_smoke_${v}.log"
  echo ">>> [SMOKE PASS] $v"
done

run_q() {
  local name="$1"
  local variant="$2"
  shift 2
  if [ -f "$WORK_ROOT/runs/$name/final_report.json" ]; then
    echo ">>> [SKIP $name] final_report.json already exists ($(date))"
    return 0
  fi
  echo ">>> [START $name] ($variant) $(date)"
  "$PY" "$SCRIPT" \
    --variant "$variant" \
    --work-root "$WORK_ROOT" \
    --cache "$CACHE" \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$PHYS3D_DIR" \
    --pretrained-file "$PRETRAINED" \
    --vendor-dir "$VMAMBA_VENDOR_DIR" \
    --run-name "$name" \
    --bs-1024 4 \
    --bs-512 16 \
    --eff-batch 16 \
    --eval-batch-1024 4 \
    --eval-batch-512 16 \
    --min-epochs 10 \
    --patience 5 \
    --max-epochs 60 \
    --clean-min-calib 0.986 \
    "$@" > "$WORK_ROOT/logs/${name}.log" 2>&1
  echo ">>> [DONE $name] $(date)"
}

echo "=== [GPU1 LIGHT-V3 (<20M) 4-PARADIGM QUEUE START] $(date) ==="

# Q1: 范式 1 — RAFT 4D 特征-轮廓相关体 + 4步 ConvGRU 刚性配准（直击 shift 83.8% 未搬动）
run_q q1_raft_corr_align q1_raft_corr --lr 1.5e-4 --stage0-rgb-epochs 0

# Q2: 范式 2 — s1/s2 原生高分双流 + 宽 FPN + 3D 屋顶/地基/立面/倾角几何一致性 + Stage0 独立预热（直击 57% Backbone 死锁）
run_q q2_hires_geom3d_dual q2_hires_geom3d --lr 1.5e-4 --stage0-rgb-epochs 6

# Q3: 范式 3 — Mask2Former 式实例 Query + 本图 In-Context Target Bank（直击空白区远区幻觉与缺角）
run_q q3_incontext_query_inst q3_incontext_query --lr 1.5e-4 --stage0-rgb-epochs 0

# Q4: 范式 4 — 三大范式融合体 (<20M, 4D 刚性配准 + 高分 3D 几何 + 实例 Query 与图内上下文 + Stage0 预热)
run_q q4_trinity_lite20m q4_trinity_20m --lr 1.4e-4 --stage0-rgb-epochs 6

echo "=== [GPU1 LIGHT-V3 (<20M) 4-PARADIGM QUEUE ALL DONE] $(date) ==="
