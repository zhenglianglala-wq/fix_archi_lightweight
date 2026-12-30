#!/usr/bin/env bash
set -euo pipefail

# 固定 ResNet18 主干的 5 组单因素模块对照队列（严格仅用 GPU 1，保护 GPU 0 Qwen3.8）
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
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
  echo "[$(date '+%F %T')] 开始单因素实验: $name (固定 ResNet18, GPU=$CUDA_VISIBLE_DEVICES)"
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

run_exp "m0_r18_base"               "$MODULE/configs/m0_r18_base.json"
run_exp "m1_r18_warp"               "$MODULE/configs/m1_r18_warp.json"
run_exp "m2_r18_aspp"               "$MODULE/configs/m2_r18_aspp.json"
run_exp "m3_r18_highfreq_boundary"  "$MODULE/configs/m3_r18_highfreq_boundary.json"
run_exp "m4_r18_conflict_attn"      "$MODULE/configs/m4_r18_conflict_attn.json"

# 汇总 5 组固定 ResNet18 单因素模块 1024 审核结果（含分模式明细）
"$PYTHON_BIN" - <<PY
import json
from pathlib import Path
runs_dir = Path("$WORK_ROOT") / "runs"
rows = []
for name in ("m0_r18_base", "m1_r18_warp", "m2_r18_aspp", "m3_r18_highfreq_boundary", "m4_r18_conflict_attn"):
    rp = runs_dir / name / "final_report.json"
    if rp.exists():
        d = json.loads(rp.read_text(encoding="utf-8"))
        g = d["audit_1024_gated"]
        ng = d["audit_1024_nogate"]
        bm = g["by_mode"]
        rows.append({
            "run_name": name,
            "modules": d.get("modules", {}),
            "params": d["total_parameters"],
            "nogate_corrupted_iou": ng["final_corrupted_macro_iou"],
            "nogate_clean_iou": ng["clean_iou"],
            "gated_corrupted_iou": g["final_corrupted_macro_iou"],
            "gated_clean_iou": g["clean_iou"],
            "rgb_only_iou": g["rgb_only_iou"],
            "shift_iou": bm.get("shift", {}).get("final_iou"),
            "partial_iou": bm.get("partial", {}).get("final_iou"),
            "missing_iou": bm.get("missing", {}).get("final_iou"),
            "mixed_iou": bm.get("mixed", {}).get("final_iou"),
            "net_errors_removed": g["corrupted_net_errors_removed"],
            "edit_precision": g["corrupted_edit_precision"],
            "selected_rule": d["selected_rule"],
        })
out = runs_dir / "r18_modules_summary_20261128.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("汇总完成:", out)
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
