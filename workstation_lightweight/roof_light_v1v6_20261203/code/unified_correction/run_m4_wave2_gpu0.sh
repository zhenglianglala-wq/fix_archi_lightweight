#!/usr/bin/env bash
set -euo pipefail

# GPU 0 并行进阶队列（不含拉低 clean 的 ASPP，专攻 Focal-Tversky + 多尺度 + 1024微调）
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

MODULE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${PYTHON_BIN:?请先设置 PYTHON_BIN}"
: "${WORK_ROOT:?请先设置 WORK_ROOT}"
: "${CACHE_ROOT:?请先设置 CACHE_ROOT}"
: "${R18_WEIGHT:?请先设置 R18_WEIGHT}"

mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/tmp" "$WORK_ROOT/cache/torch" "$WORK_ROOT/cache/cuda" "$WORK_ROOT/cache/triton" "$WORK_ROOT/runs"
export TMPDIR="$WORK_ROOT/tmp"
export TORCH_HOME="$WORK_ROOT/cache/torch"
export CUDA_CACHE_PATH="$WORK_ROOT/cache/cuda"
export TRITON_CACHE_DIR="$WORK_ROOT/cache/triton"
export PYTHONPYCACHEPREFIX="$WORK_ROOT/cache/pycache"

run_exp() {
  local name="$1"
  local cfg="$2"
  echo "============================================================"
  echo "[$(date '+%F %T')] 开始 GPU0 并行进阶实验: $name (固定 ResNet18, GPU=0)"
  echo "============================================================"
  if "$PYTHON_BIN" "$MODULE/train.py" \
    --work-root "$WORK_ROOT" \
    --cache "$CACHE_ROOT" \
    --config "$cfg" \
    --imagenet-file "$R18_WEIGHT" \
    --run-name "$name" \
    > "$WORK_ROOT/logs/${name}.log" 2>&1; then
    echo "[$(date '+%F %T')] 完成实验: $name"
  else
    echo "[$(date '+%F %T')] 实验失败(继续下一个): $name，详见 $WORK_ROOT/logs/${name}.log"
  fi
}

run_exp "w2_e5_m4_tversky_ms_1024ft"       "$MODULE/configs/w2_e5_m4_tversky_ms_1024ft.json"
run_exp "w2_e6_m4_tversky_mildedge_1024ft" "$MODULE/configs/w2_e6_m4_tversky_mildedge_1024ft.json"
