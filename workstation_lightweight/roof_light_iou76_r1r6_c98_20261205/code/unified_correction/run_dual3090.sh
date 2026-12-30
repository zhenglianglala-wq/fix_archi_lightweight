#!/usr/bin/env bash
set -euo pipefail

MODULE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${PYTHON_BIN:?请先设置 PYTHON_BIN}"
: "${WORK_ROOT:?请先设置 WORK_ROOT}"
: "${CACHE_ROOT:?请先设置 CACHE_ROOT}"

mkdir -p "$WORK_ROOT/tmp" "$WORK_ROOT/cache/torch" "$WORK_ROOT/cache/cuda" "$WORK_ROOT/cache/triton"
export TMPDIR="$WORK_ROOT/tmp"
export TORCH_HOME="$WORK_ROOT/cache/torch"
export CUDA_CACHE_PATH="$WORK_ROOT/cache/cuda"
export TRITON_CACHE_DIR="$WORK_ROOT/cache/triton"
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

EXTRA=()
if [[ -n "${IMAGENET_FILE:-}" ]]; then
  EXTRA+=(--imagenet-file "$IMAGENET_FILE")
fi

"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" \
  "$MODULE/train.py" \
  --work-root "$WORK_ROOT" \
  --cache "$CACHE_ROOT" \
  --config "${CONFIG_PATH:-$MODULE/configs/dual3090.json}" \
  --run-name "${RUN_NAME:-unified_v1}" \
  "${EXTRA[@]}"
