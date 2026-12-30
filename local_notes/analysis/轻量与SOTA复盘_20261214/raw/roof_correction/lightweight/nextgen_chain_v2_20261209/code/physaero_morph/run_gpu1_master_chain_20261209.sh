#!/usr/bin/env bash
# GPU 1 统一串行总队列 V2（严格只用 GPU 1，严禁触碰 GPU 0，零内存流式 1ms 校准）：
#   Stage A: 修复版 Light-V3 (Q1–Q4, 严格原生 1024/512, 保留中文推理诊错图)
#   Stage B: 纯净背景剥离 Solo + 完整三阶段背景剥离融合对照 (保留中文推理诊错图与剥离热力图)
#   Stage C: 跨领域新一代 PhysAero-MorphNet (4源BSS × 曼哈顿双轴方向条带 × 4步ARD-PDE × 能量势阱，不导出推理图)
#   Stage D: 跳出 VMamba 四大范式跃迁 BreakoutHRNet-PolySDF (HRNet-W18 × 误差分流RoI-SDF × 32顶点环形吸附 × 空白目标库，不导出推理图)
# 全系严格 < 20.0M、零蒸馏零教师、严格原生 1024+512（无动态缩放）、下限 10 轮/早停 5 轮/无紧上限 (60)。
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BASE="/home/sxzx409/roof_correction/lightweight"
SUITE_ROOT="${SUITE_ROOT:-$BASE/nextgen_chain_v2_20261209}"
CODE_DIR="$SUITE_ROOT/code"
LIGHT_CODE="$BASE/roof_light_iou76_r1r6_c98_20261205/code"
CACHE="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1"
MANIFEST="/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/bonai_only_empty_manifest.json"
PHYS3D_DIR="$BASE/roof_light_iou76_r1r6_c98_20261205/phys3d_cache"
PRETRAINED_VMAMBA="/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth"
PRETRAINED_HRNET_W32="/home/sxzx409/.cache/torch/hub/checkpoints/hrnetv2_w32-dc9eeb4f.pth"
PY="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python"
WAIT_PID="${WAIT_PID:-}"

export VMAMBA_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models"
export CC="/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc"
export PYTHONPATH="$CODE_DIR:$CODE_DIR/shared_eval:$CODE_DIR/light_v3_fixed:$CODE_DIR/bg_peel_v4:$CODE_DIR/physaero_morph:$CODE_DIR/breakout_hrnet_polysdf:$LIGHT_CODE:$LIGHT_CODE/light_correction:${PYTHONPATH:-}"

Q_ROOT="$BASE/light_v3_fixed_v2_20261209"
PEEL_ROOT="$BASE/bgpeel_v4_suite_v2_20261209"
NEXT_ROOT="$BASE/physaero_morph_v2_20261209"
BREAK_ROOT="$BASE/breakout_hrnet_polysdf_20261209"
mkdir -p "$SUITE_ROOT/logs" "$Q_ROOT/logs" "$Q_ROOT/runs" "$PEEL_ROOT/logs" "$PEEL_ROOT/runs" "$NEXT_ROOT/logs" "$NEXT_ROOT/runs" "$BREAK_ROOT/logs" "$BREAK_ROOT/runs"

if [ -n "$WAIT_PID" ]; then
  echo ">>> [GPU1 Master Chain V2] Waiting for PID $WAIT_PID to finish... ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 15
  done
  echo ">>> [GPU1 Master Chain V2] PID $WAIT_PID exited at $(date), starting serialized GPU1 chain!"
fi

run_with_bs_fallback() {
  local work_root="$1"
  local name="$2"
  local bs_list="$3"
  local eval_bs="$4"
  shift 4
  if [ -f "$work_root/runs/$name/final_report.json" ]; then
    echo ">>> [SKIP $name] final_report.json exists ($(date))"
    return 0
  fi
  for bs in $bs_list; do
    local eb="$eval_bs"
    [ "$bs" -eq 1 ] && eb=1
    echo ">>> [TRY $name] bs_1024=$bs eval_bs_1024=$eb ($(date))"
    if "$@" --bs-1024 "$bs" --bs-512 8 --eff-batch 16 --eval-batch-1024 "$eb" --eval-batch-512 8 > "$work_root/logs/${name}.log" 2>&1; then
      return 0
    fi
    if grep -qiE "out of memory|CUDNN_STATUS_ALLOC_FAILED|CUDA error: out of memory" "$work_root/logs/${name}.log" 2>/dev/null; then
      echo ">>> [OOM FALLBACK $name] bs_1024=$bs hit OOM, trying next smaller bs... ($(date))"
      sleep 3
      continue
    fi
    echo ">>> [ERROR $name] failed with non-OOM error, check $work_root/logs/${name}.log ($(date))"
    return 1
  done
  echo ">>> [ERROR $name] exhausted all bs fallback options ($bs_list) ($(date))"
  return 1
}

run_q() {
  local name="$1"
  local variant="$2"
  shift 2
  run_with_bs_fallback "$Q_ROOT" "$name" "2 1" 2     "$PY" "$CODE_DIR/light_v3_fixed/train_v3_fixed.py"     --variant "$variant"     --work-root "$Q_ROOT"     --cache "$CACHE"     --multi-data-manifest "$MANIFEST"     --phys3d-dir "$PHYS3D_DIR"     --pretrained-file "$PRETRAINED_VMAMBA"     --vendor-dir "$VMAMBA_VENDOR_DIR"     --run-name "$name"     --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986     "$@"
  echo ">>> [DONE FIXED-Q $name] $(date)"
}

run_peel() {
  local name="$1"
  local variant="$2"
  shift 2
  run_with_bs_fallback "$PEEL_ROOT" "$name" "4 3 2 1" 4     "$PY" "$CODE_DIR/bg_peel_v4/train_bgpeel_v4.py"     --variant "$variant"     --work-root "$PEEL_ROOT"     --cache "$CACHE"     --multi-data-manifest "$MANIFEST"     --phys3d-dir "$PHYS3D_DIR"     --pretrained-file "$PRETRAINED_VMAMBA"     --vendor-dir "$VMAMBA_VENDOR_DIR"     --run-name "$name"     --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986     "$@"
  echo ">>> [DONE BGPEEL $name] $(date)"
}

run_physaero() {
  local name="$1"
  shift 1
  run_with_bs_fallback "$NEXT_ROOT" "$name" "4 3 2 1" 4     "$PY" "$CODE_DIR/physaero_morph/train_physaero.py"     --work-root "$NEXT_ROOT"     --cache "$CACHE"     --multi-data-manifest "$MANIFEST"     --phys3d-dir "$PHYS3D_DIR"     --pretrained-file "$PRETRAINED_VMAMBA"     --vendor-dir "$VMAMBA_VENDOR_DIR"     --run-name "$name"     --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986     "$@"
  echo ">>> [DONE NEXTGEN-PHYSAERO $name] $(date)"
}

run_breakout() {
  local name="$1"
  shift 1
  run_with_bs_fallback "$BREAK_ROOT" "$name" "4 3 2 1" 4     "$PY" "$CODE_DIR/breakout_hrnet_polysdf/train_breakout.py"     --work-root "$BREAK_ROOT"     --cache "$CACHE"     --multi-data-manifest "$MANIFEST"     --phys3d-dir "$PHYS3D_DIR"     --pretrained-w32-file "$PRETRAINED_HRNET_W32"     --run-name "$name"     --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986     "$@"
  echo ">>> [DONE BREAKOUT-HRNET-POLYSDF $name] $(date)"
}

echo "=== [STAGE A: FIXED LIGHT-V3 Q1–Q4 (WITH VISUAL AUDIT)] $(date) ==="
run_q q1_raft_corr_align q1_raft_corr --lr 1.5e-4 --stage0-rgb-epochs 0
run_q q2_hires_geom3d_dual q2_hires_geom3d --lr 1.5e-4 --stage0-rgb-epochs 6
run_q q3_incontext_query_inst q3_incontext_query --lr 1.5e-4 --stage0-rgb-epochs 0
run_q q4_trinity_lite20m q4_trinity_20m --lr 1.4e-4 --stage0-rgb-epochs 6

echo "=== [STAGE B: PURE BACKGROUND PEELING SOLO + COMPLETE BGPEEL-V4 (WITH VISUAL AUDIT)] $(date) ==="
run_peel pure_bgpeel_solo_3ds pure_bgpeel_solo --lr 1.5e-4 --stage0-rgb-epochs 6
run_peel bgpeel_v4_complete_3ds bgpeel_complete --lr 1.5e-4 --stage0-rgb-epochs 6

echo "=== [STAGE C: NEXT-GEN CROSS-DOMAIN PHYSAERO-MORPHNET (NO VISUAL AUDIT)] $(date) ==="
run_physaero physaero_morph_v1_3ds --lr 1.4e-4 --stage0-rgb-epochs 6

echo "=== [STAGE D: NON-VMAMBA 4-PARADIGM BREAKOUT HRNET-POLYSDF (NO VISUAL AUDIT)] $(date) ==="
run_breakout breakout_hrnet_polysdf_3ds --lr 2.0e-4 --stage0-rgb-epochs 6

echo "=== [GPU1 MASTER CHAIN V2 ALL DONE] $(date) ==="
