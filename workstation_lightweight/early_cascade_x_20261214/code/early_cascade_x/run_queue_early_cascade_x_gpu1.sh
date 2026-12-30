#!/usr/bin/env bash
# GPU 1 新一代跨思维轻量化实验串行接力队列（X1–X4，严格只用 GPU 1，严禁触碰 GPU 0）：
#   - X1: x1_early_cascade_crm_hrnet18   (~13.0M, HRNet-W18 W32切片 + Early-Prior 7ch + s2边缘 + 2步级联 + CAM + S0 3D)
#   - X2: x2_deq_error_feedback_mamba    (~16.5M, 控制论/DEQ误差创新与不确定性熵闭环 + Early-Prior Lite-VMamba-T 3步不动点)
#   - X3: x3_flow_morph_cascade_hrnet18  (~14.0M, 视频光流/医学配准 4D相关体自监督刚性配准 + HRNet-W18 2步级联，专攻SHIFT)
#   - X4: x4_spectral_ffc_cond_peel_r50  (~13.5M, 2D FFT LaMa频谱全局混合 + 先验条件化三层软背景剥离 + ResNet50-0.625x 级联)
# 统一三数据集原生多尺寸 (BONAI 1024 + WHU 512 + Inria 1024)，mild85，零 Stage-0，下限 10 轮/早停 5 轮/无紧上限 (60)。
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

BASE="/home/sxzx409/roof_correction/lightweight"
SUITE_ROOT="${SUITE_ROOT:-$BASE/early_cascade_x_20261214}"
CODE_DIR="$SUITE_ROOT/code"
LIGHT_CODE="$BASE/roof_light_iou76_r1r6_c98_20261205/code"
CACHE="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1"
MANIFEST="/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json"
PHYS3D_DIR="$BASE/roof_light_iou76_r1r6_c98_20261205/phys3d_cache"
PRETRAINED_HRNET_W32="/home/sxzx409/.cache/torch/hub/checkpoints/hrnetv2_w32-dc9eeb4f.pth"
PRETRAINED_VMAMBA="/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth"
PRETRAINED_R50="/home/sxzx409/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
PY="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python"
WAIT_PID="${WAIT_PID:-249979}"

export VMAMBA_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models"
export CC="/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc"
export PYTHONPATH="$CODE_DIR:$CODE_DIR/early_cascade_x:$CODE_DIR/shared_eval:$LIGHT_CODE:$LIGHT_CODE/light_correction:${PYTHONPATH:-}"

mkdir -p "$SUITE_ROOT/logs" "$SUITE_ROOT/runs"

if [ -n "$WAIT_PID" ]; then
  echo ">>> [GPU1 Early-Cascade-X Queue] Waiting for PID $WAIT_PID to finish... ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 20
  done
  echo ">>> [GPU1 Early-Cascade-X Queue] PID $WAIT_PID exited at $(date), starting X1-X4 queue!"
fi

run_with_bs_fallback() {
  local name="$1"
  local bs_list="$2"
  local eval_bs1024="$3"
  shift 3
  if [ -f "$SUITE_ROOT/runs/$name/final_report.json" ]; then
    echo ">>> [SKIP $name] final_report.json exists ($(date))"
    return 0
  fi
  local ok=0
  for bs1024 in $bs_list; do
    local bs512=$(( bs1024 * 4 ))
    if [ "$bs512" -gt 12 ]; then bs512=12; fi
    echo ">>> [START $name] bs_1024=$bs1024 bs_512=$bs512 ($(date))"
    if "$@" --bs-1024 "$bs1024" --bs-512 "$bs512" --eval-batch-1024 "$eval_bs1024" \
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

# 0. GPU 1 BF16 快速全变体冒烟核验（约 2 分钟，确保实机 CUDA/BF16/3D 缓存/预训练权重全通过）
echo ">>> [SMOKE] Running GPU1 BF16 smoke check for x1..x4 ($(date))"
for v in x1 x2 x3 x4; do
  "$PY" "$CODE_DIR/early_cascade_x/train_x.py" \
    --variant "$v" \
    --work-root "$SUITE_ROOT/smoke_tmp" \
    --cache "$CACHE" \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$PHYS3D_DIR" \
    --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
    --pretrained-vmamba-file "$PRETRAINED_VMAMBA" \
    --pretrained-r50-file "$PRETRAINED_R50" \
    --vendor-dir "$VMAMBA_VENDOR_DIR" \
    --run-name "smoke_${v}" \
    --functional-test \
    > "$SUITE_ROOT/logs/smoke_${v}.log" 2>&1
  echo ">>> [SMOKE PASS] $v ($(date))"
done
rm -rf "$SUITE_ROOT/smoke_tmp"

# 1. X1: Early-Prior HRNet-W18 × 2-Pass CascadePSP × CRM CAM × S0 3D
run_with_bs_fallback "x1_early_cascade_crm_hrnet18" "4 2 1" 2 \
  "$PY" "$CODE_DIR/early_cascade_x/train_x.py" \
  --variant x1 \
  --work-root "$SUITE_ROOT" \
  --cache "$CACHE" \
  --multi-data-manifest "$MANIFEST" \
  --phys3d-dir "$PHYS3D_DIR" \
  --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
  --run-name "x1_early_cascade_crm_hrnet18" \
  --lr 1.5e-4 --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986

# 2. X3: Optical Flow / 4D Corr Self-Supervised Registration → 2-Pass Cascade HRNet-W18 (专攻 SHIFT)
run_with_bs_fallback "x3_flow_morph_cascade_hrnet18" "4 2 1" 2 \
  "$PY" "$CODE_DIR/early_cascade_x/train_x.py" \
  --variant x3 \
  --work-root "$SUITE_ROOT" \
  --cache "$CACHE" \
  --multi-data-manifest "$MANIFEST" \
  --phys3d-dir "$PHYS3D_DIR" \
  --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
  --run-name "x3_flow_morph_cascade_hrnet18" \
  --lr 1.5e-4 --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.986

# 3. Native X4, X2, X1, X5. Same queue PID keeps downstream CRM waiting.
exec bash "/home/sxzx409/roof_correction/lightweight/early_cascade_native_20261215/code/queue_gpu1.sh"
exit 1
#                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             
