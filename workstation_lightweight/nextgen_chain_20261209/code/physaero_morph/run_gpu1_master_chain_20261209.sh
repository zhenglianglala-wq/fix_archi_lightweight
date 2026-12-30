#!/usr/bin/env bash
# GPU 1 统一串行总接力队列（严格只用 GPU 1，严禁触碰 GPU 0，绝不热覆盖在跑目录）：
# 等待第一波基线+SOTA (PID 3189458) 退出后，按顺序执行：
#   Stage A: 修复版 Light-V3 (Q1–Q4, 严格原生 1024/512 无动态缩放, 自动导出中文推理错例图)
#   Stage B: 纯净背景剥离独立实验 (pure_bgpeel_solo_3ds) + 完整三阶段背景剥离融合对照 (bgpeel_v4_complete_3ds)
#   Stage C: 跨领域新一代架构 PhysAero-MorphNet (4源BSS × 曼哈顿双轴方向条带 × 4步ARD-PDE × 能量势阱)
# 全系严格 < 20.0M、零蒸馏零教师、原生 1024+512、1ms 位精确校准、下限 10 轮/早停 5 轮/无紧上限 (60)。
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

BASE="/home/sxzx409/roof_correction/lightweight"
SUITE_ROOT="${SUITE_ROOT:-$BASE/nextgen_chain_20261209}"
CODE_DIR="$SUITE_ROOT/code"
LIGHT_CODE="$BASE/roof_light_iou76_r1r6_c98_20261205/code"
CACHE="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1"
MANIFEST="/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json"
PHYS3D_DIR="$BASE/roof_light_iou76_r1r6_c98_20261205/phys3d_cache"
PRETRAINED="/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth"
PY="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python"
WAIT_PID="${WAIT_PID:-3189458}"

export VMAMBA_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models"
export CC="/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc"
export PYTHONPATH="$CODE_DIR:$CODE_DIR/shared_eval:$CODE_DIR/light_v3_fixed:$CODE_DIR/bg_peel_v4:$CODE_DIR/physaero_morph:$LIGHT_CODE:$LIGHT_CODE/light_correction:${PYTHONPATH:-}"

Q_ROOT="$BASE/light_v3_fixed_20261209"
PEEL_ROOT="$BASE/bgpeel_v4_suite_20261209"
NEXT_ROOT="$BASE/physaero_morph_v1_20261209"
mkdir -p "$SUITE_ROOT/logs" "$Q_ROOT/logs" "$Q_ROOT/runs" "$PEEL_ROOT/logs" "$PEEL_ROOT/runs" "$NEXT_ROOT/logs" "$NEXT_ROOT/runs"

if [ -n "$WAIT_PID" ]; then
  echo ">>> [GPU1 Master Chain] Waiting for Wave-1 PID $WAIT_PID to finish... ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 15
  done
  echo ">>> [GPU1 Master Chain] PID $WAIT_PID exited at $(date), starting serialized GPU1 chain!"
fi

run_q() {
  local name="$1"
  local variant="$2"
  shift 2
  if [ -f "$Q_ROOT/runs/$name/final_report.json" ]; then
    echo ">>> [SKIP $name] final_report.json exists ($(date))"
    return 0
  fi
  echo ">>> [START FIXED-Q $name] ($variant) $(date)"
  "$PY" "$CODE_DIR/light_v3_fixed/train_v3_fixed.py" \
    --variant "$variant" \
    --work-root "$Q_ROOT" \
    --cache "$CACHE" \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$PHYS3D_DIR" \
    --pretrained-file "$PRETRAINED" \
    --vendor-dir "$VMAMBA_VENDOR_DIR" \
    --run-name "$name" \
    --bs-1024 2 --bs-512 8 --eff-batch 16 \
    --eval-batch-1024 2 --eval-batch-512 8 \
    --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986 \
    "$@" > "$Q_ROOT/logs/${name}.log" 2>&1
  echo ">>> [DONE FIXED-Q $name] $(date)"
}

run_peel() {
  local name="$1"
  local variant="$2"
  shift 2
  if [ -f "$PEEL_ROOT/runs/$name/final_report.json" ]; then
    echo ">>> [SKIP $name] final_report.json exists ($(date))"
    return 0
  fi
  echo ">>> [START BGPEEL $name] ($variant) $(date)"
  "$PY" "$CODE_DIR/bg_peel_v4/train_bgpeel_v4.py" \
    --variant "$variant" \
    --work-root "$PEEL_ROOT" \
    --cache "$CACHE" \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$PHYS3D_DIR" \
    --pretrained-file "$PRETRAINED" \
    --vendor-dir "$VMAMBA_VENDOR_DIR" \
    --run-name "$name" \
    --bs-1024 2 --bs-512 8 --eff-batch 16 \
    --eval-batch-1024 2 --eval-batch-512 8 \
    --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986 \
    "$@" > "$PEEL_ROOT/logs/${name}.log" 2>&1
  echo ">>> [DONE BGPEEL $name] $(date)"
}

run_physaero() {
  local name="$1"
  shift 1
  if [ -f "$NEXT_ROOT/runs/$name/final_report.json" ]; then
    echo ">>> [SKIP $name] final_report.json exists ($(date))"
    return 0
  fi
  echo ">>> [START NEXTGEN $name] $(date)"
  "$PY" "$CODE_DIR/physaero_morph/train_physaero.py" \
    --work-root "$NEXT_ROOT" \
    --cache "$CACHE" \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$PHYS3D_DIR" \
    --pretrained-file "$PRETRAINED" \
    --vendor-dir "$VMAMBA_VENDOR_DIR" \
    --run-name "$name" \
    --bs-1024 2 --bs-512 8 --eff-batch 16 \
    --eval-batch-1024 2 --eval-batch-512 8 \
    --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986 \
    "$@" > "$NEXT_ROOT/logs/${name}.log" 2>&1
  echo ">>> [DONE NEXTGEN $name] $(date)"
}

echo "=== [GPU1 BF16 PREFLIGHT SMOKE CHECKS] $(date) ==="
"$PY" "$CODE_DIR/light_v3_fixed/train_v3_fixed.py" --variant q4_trinity_20m --work-root "$Q_ROOT" --cache "$CACHE" --multi-data-manifest "$MANIFEST" --phys3d-dir "$PHYS3D_DIR" --pretrained-file "$PRETRAINED" --vendor-dir "$VMAMBA_VENDOR_DIR" --run-name _smoke_q4 --functional-test > "$Q_ROOT/logs/_smoke_q4.log" 2>&1
rm -rf "$Q_ROOT/runs/_smoke_q4" "$Q_ROOT/logs/_smoke_q4.log"
echo ">>> [SMOKE PASS] Fixed Q4 + Visual Audit"

"$PY" "$CODE_DIR/bg_peel_v4/train_bgpeel_v4.py" --variant pure_bgpeel_solo --work-root "$PEEL_ROOT" --cache "$CACHE" --multi-data-manifest "$MANIFEST" --phys3d-dir "$PHYS3D_DIR" --pretrained-file "$PRETRAINED" --vendor-dir "$VMAMBA_VENDOR_DIR" --run-name _smoke_pure_peel --functional-test > "$PEEL_ROOT/logs/_smoke_pure_peel.log" 2>&1
rm -rf "$PEEL_ROOT/runs/_smoke_pure_peel" "$PEEL_ROOT/logs/_smoke_pure_peel.log"
echo ">>> [SMOKE PASS] Pure BgPeel Solo + Visual Audit"

"$PY" "$CODE_DIR/physaero_morph/train_physaero.py" --work-root "$NEXT_ROOT" --cache "$CACHE" --multi-data-manifest "$MANIFEST" --phys3d-dir "$PHYS3D_DIR" --pretrained-file "$PRETRAINED" --vendor-dir "$VMAMBA_VENDOR_DIR" --run-name _smoke_physaero --functional-test > "$NEXT_ROOT/logs/_smoke_physaero.log" 2>&1
rm -rf "$NEXT_ROOT/runs/_smoke_physaero" "$NEXT_ROOT/logs/_smoke_physaero.log"
echo ">>> [SMOKE PASS] PhysAero-MorphNet + Visual Audit"

echo "=== [STAGE A: FIXED LIGHT-V3 Q1–Q4 + VISUAL AUDIT] $(date) ==="
run_q q1_raft_corr_align q1_raft_corr --lr 1.5e-4 --stage0-rgb-epochs 0
run_q q2_hires_geom3d_dual q2_hires_geom3d --lr 1.5e-4 --stage0-rgb-epochs 6
run_q q3_incontext_query_inst q3_incontext_query --lr 1.5e-4 --stage0-rgb-epochs 0
run_q q4_trinity_lite20m q4_trinity_20m --lr 1.4e-4 --stage0-rgb-epochs 6

echo "=== [STAGE B: PURE BACKGROUND PEELING SOLO + COMPLETE BGPEEL-V4] $(date) ==="
run_peel pure_bgpeel_solo_3ds pure_bgpeel_solo --lr 1.5e-4 --stage0-rgb-epochs 6
run_peel bgpeel_v4_complete_3ds bgpeel_complete --lr 1.5e-4 --stage0-rgb-epochs 6

echo "=== [STAGE C: NEXT-GEN CROSS-DOMAIN PHYSAERO-MORPHNET] $(date) ==="
run_physaero physaero_morph_v1_3ds --lr 1.4e-4 --stage0-rgb-epochs 6

echo "=== [GPU1 MASTER CHAIN ALL DONE] $(date) ==="
