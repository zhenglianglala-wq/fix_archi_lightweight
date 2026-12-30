#!/usr/bin/env bash
# GPU 1 独立对照队列（不触碰 GPU 0，独立工作目录绝不热覆盖旧实验）：
# 1. 最原始基线 VMamba-T (raw_vmamba_t_3ds, 官方 ImageNet-1k 预训练, 0 自研模块)
# 2. 最原始基线 OverLoCK-T (raw_overlock_t_3ds, 官方 ImageNet-1k 预训练, 0 自研模块)
# 3. SOTA-1: CRM (CVPR 2022, ~9.3M 轻量级连续隐式对齐纠错)
# 4. SOTA-2: CascadePSP (CVPR 2020, ResNet-50 级联多尺度纠错)
# 5. SOTA-3: SegRefiner (NeurIPS 2023, 官方 DenoiseUNet 离散扩散纠错)
# 统一协议：三数据集 mild85 (~75.6% 输入)、下限 10 轮、早停耐心 5 轮、原生多尺寸审核 (BONAI 1024 / WHU 512 / Inria 1024)、clean >= 98%
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

WORK_ROOT="${WORK_ROOT:-/home/sxzx409/roof_correction/lightweight/bench_baselines_sota_3ds_20261209}"
LIGHT_CODE="/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205/code"
UNIFIED_CODE="/home/sxzx409/roof_backbone2025_20261202/code/unified_correction"
SOTA_OLD_CODE="/home/sxzx409/roof_sota_bench_20261202/code"
CACHE="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1"
MANIFEST="/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json"
PY="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python"
PY_OVERLOCK="/home/sxzx409/miniconda3/envs/cug_overlock/bin/python"

export VMAMBA_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models"
export OVERLOCK_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/OverLoCK"
export CC="/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc"
export PYTHONPATH="$WORK_ROOT/code:$LIGHT_CODE:$LIGHT_CODE/light_correction:$UNIFIED_CODE:$SOTA_OLD_CODE:/home/sxzx409/roof_backbone2025_20261202/pylibs:${PYTHONPATH:-}"

VMAMBA_W="/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth"
OVERLOCK_W="/home/sxzx409/roof_backbone2025_20261202/weights/overlock_t_in1k_224.pth"
R50_W="/home/sxzx409/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
SEGREFINER_REPO="/home/sxzx409/roof_sota_bench_20261202/repos/SegRefiner"

mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/runs"
SCRIPT="$WORK_ROOT/code/benchmark_3ds_baselines_sota.py"

run_one() {
  local pybin="$1"
  local name="$2"
  shift 2
  if [ -f "$WORK_ROOT/runs/$name/final_report.json" ]; then
    echo ">>> [SKIP $name] final_report.json already exists ($(date))"
    return 0
  fi
  echo ">>> [START $name] $(date)"
  "$pybin" "$SCRIPT" \
    --work-root "$WORK_ROOT" \
    --cache "$CACHE" \
    --multi-data-manifest "$MANIFEST" \
    --run-name "$name" \
    --min-epochs 10 \
    --patience 5 \
    --max-epochs 60 \
    --clean-min-calib 0.983 \
    "$@" > "$WORK_ROOT/logs/${name}.log" 2>&1
  echo ">>> [DONE $name] $(date)"
}

echo "=== [GPU1 BASELINES + SOTA 3DS QUEUE START] $(date) ==="

run_one "$PY" raw_vmamba_t_3ds \
  --model raw_vmamba_t \
  --pretrained-file "$VMAMBA_W" \
  --vendor-dir "$VMAMBA_VENDOR_DIR" \
  --batch-per-gpu 8 --grad-accum 2 --eval-batch-1024 2 --lr 1.5e-4

run_one "$PY_OVERLOCK" raw_overlock_t_3ds \
  --model raw_overlock_t \
  --pretrained-file "$OVERLOCK_W" \
  --vendor-dir "$OVERLOCK_VENDOR_DIR" \
  --batch-per-gpu 6 --grad-accum 3 --eval-batch-1024 2 --lr 1.5e-4

run_one "$PY" sota_crm_cvpr2022_3ds \
  --model sota_crm \
  --batch-per-gpu 8 --grad-accum 2 --eval-batch-1024 2 --lr 3.0e-4

run_one "$PY" sota_cascadepsp_cvpr2020_3ds \
  --model sota_cascadepsp \
  --pretrained-file "$R50_W" \
  --batch-per-gpu 6 --grad-accum 3 --eval-batch-1024 2 --lr 1.5e-4

run_one "$PY" sota_segrefiner_neurips2023_3ds \
  --model sota_segrefiner \
  --segrefiner-repo "$SEGREFINER_REPO" \
  --segrefiner-channels 96 \
  --batch-per-gpu 4 --grad-accum 4 --eval-batch-1024 1 --lr 2.0e-4

echo "=== [GPU1 BASELINES + SOTA 3DS QUEUE ALL DONE] $(date) ==="
