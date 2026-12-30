#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
ROOT=$PWD
BASE=/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery
export CRM_CACHE="$BASE/architecture_correction/prepared/native_full_v1"
export CRM_IMAGES="$BASE/屋顶纠错迁移包_20261028_多轮训练版/architecture/datasets/BONAI"
PY="$BASE/architecture_correction/env/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$ROOT/tmp" TORCH_HOME="$ROOT/cache/torch" XDG_CACHE_HOME="$ROOT/cache" MPLCONFIGDIR="$ROOT/cache/mpl"
mkdir -p "$TMPDIR" "$TORCH_HOME" "$MPLCONFIGDIR" logs runs
export X_PHYS=/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205/phys3d_cache
export X_HRNET=/home/sxzx409/.cache/torch/hub/checkpoints/hrnetv2_w32-dc9eeb4f.pth
export X_R50=/home/sxzx409/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth
export X_MAMBA=/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth
export VMAMBA_VENDOR_DIR=/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models
export CC=/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc
export TRITON_CACHE_DIR="$ROOT/cache/triton" TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor"
