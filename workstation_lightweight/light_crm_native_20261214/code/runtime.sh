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
