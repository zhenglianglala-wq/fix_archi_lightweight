#!/usr/bin/env bash
set -euo pipefail

# 严格仅使用 GPU 1（保护 GPU 0 上的 Qwen3.8 服务）
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

MODULE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${PYTHON_BIN:?请先设置 PYTHON_BIN}"
: "${WORK_ROOT:?请先设置 WORK_ROOT}"
: "${CACHE_ROOT:?请先设置 CACHE_ROOT}"
: "${R18_WEIGHT:?请先设置 R18_WEIGHT}"
: "${R50_WEIGHT:?请先设置 R50_WEIGHT}"
: "${MITB2_WEIGHT:?请先设置 MITB2_WEIGHT}"

mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/tmp" "$WORK_ROOT/cache/torch" "$WORK_ROOT/cache/cuda" "$WORK_ROOT/cache/triton" "$WORK_ROOT/runs"
export TMPDIR="$WORK_ROOT/tmp"
export TORCH_HOME="$WORK_ROOT/cache/torch"
export CUDA_CACHE_PATH="$WORK_ROOT/cache/cuda"
export TRITON_CACHE_DIR="$WORK_ROOT/cache/triton"
export PYTHONPYCACHEPREFIX="$WORK_ROOT/cache/pycache"

run_exp() {
  local name="$1"
  local cfg="$2"
  local weight="$3"
  echo "============================================================"
  echo "[$(date '+%F %T')] 开始实验: $name (GPU=$CUDA_VISIBLE_DEVICES)"
  echo "============================================================"
  if "$PYTHON_BIN" "$MODULE/train.py" \
    --work-root "$WORK_ROOT" \
    --cache "$CACHE_ROOT" \
    --config "$cfg" \
    --imagenet-file "$weight" \
    --run-name "$name" \
    > "$WORK_ROOT/logs/${name}.log" 2>&1; then
    echo "[$(date '+%F %T')] 完成实验: $name"
  else
    echo "[$(date '+%F %T')] 实验失败(继续下一个): $name，详见 $WORK_ROOT/logs/${name}.log"
  fi
}

run_exp "exp1_r18_logit_base"       "$MODULE/configs/exp1_r18_logit_base.json"       "$R18_WEIGHT"
run_exp "exp2_r18_warp_boundary"    "$MODULE/configs/exp2_r18_warp_boundary.json"    "$R18_WEIGHT"
run_exp "exp3_r50_logit_fpn"        "$MODULE/configs/exp3_r50_logit_fpn.json"        "$R50_WEIGHT"
run_exp "exp4_mitb2_warp_boundary"  "$MODULE/configs/exp4_mitb2_warp_boundary.json"  "$MITB2_WEIGHT"

# 汇总全部实验 1024 审核结果
"$PYTHON_BIN" - <<PY
import json
from pathlib import Path
runs_dir = Path("$WORK_ROOT") / "runs"
rows = []
for name in ("exp1_r18_logit_base", "exp2_r18_warp_boundary", "exp3_r50_logit_fpn", "exp4_mitb2_warp_boundary"):
    rp = runs_dir / name / "final_report.json"
    if rp.exists():
        d = json.loads(rp.read_text(encoding="utf-8"))
        g = d["audit_1024_gated"]
        ng = d["audit_1024_nogate"]
        rows.append({
            "run_name": name,
            "encoder": d["encoder_name"],
            "use_warp": d["use_warp"],
            "params": d["total_parameters"],
            "nogate_corrupted_iou": ng["final_corrupted_macro_iou"],
            "nogate_clean_iou": ng["clean_iou"],
            "gated_corrupted_iou": g["final_corrupted_macro_iou"],
            "gated_clean_iou": g["clean_iou"],
            "rgb_only_iou": g["rgb_only_iou"],
            "net_errors_removed": g["corrupted_net_errors_removed"],
            "edit_precision": g["corrupted_edit_precision"],
            "selected_rule": d["selected_rule"],
        })
out = runs_dir / "queue_summary_20261128.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("汇总完成:", out)
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
