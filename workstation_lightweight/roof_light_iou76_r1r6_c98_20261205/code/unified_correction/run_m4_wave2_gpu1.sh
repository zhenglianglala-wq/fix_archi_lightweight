#!/usr/bin/env bash
set -euo pipefail

# 基于 m4_r18_conflict_attn 的 Wave 2 进阶 4 组实验队列（固定 ResNet18，严格仅用 GPU 1）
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
  echo "[$(date '+%F %T')] 开始 Wave 2 进阶实验: $name (固定 ResNet18, GPU=$CUDA_VISIBLE_DEVICES)"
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

run_exp "w2_e1_m4_aspp"              "$MODULE/configs/w2_e1_m4_aspp.json"
run_exp "w2_e2_m4_missing_tversky"   "$MODULE/configs/w2_e2_m4_missing_tversky.json"
run_exp "w2_e3_m4_multiscale_1024ft" "$MODULE/configs/w2_e3_m4_multiscale_1024ft.json"
run_exp "w2_e4_m4_full_combo"        "$MODULE/configs/w2_e4_m4_full_combo.json"

"$PYTHON_BIN" - <<PY
import json
from pathlib import Path
runs_dir = Path("$WORK_ROOT") / "runs"
rows = []
for name in ("w2_e1_m4_aspp", "w2_e2_m4_missing_tversky", "w2_e3_m4_multiscale_1024ft", "w2_e4_m4_full_combo"):
    rp = runs_dir / name / "final_report.json"
    if rp.exists():
        d = json.loads(rp.read_text(encoding="utf-8"))
        ng = d["audit_1024_nogate"]
        g = d["audit_1024_gated"]
        tta = d.get("audit_1024_r1_nogate_tta4", {})
        bm = tta.get("by_mode", ng["by_mode"])
        rows.append({
            "run_name": name,
            "params": d["total_parameters"],
            "nogate_iou": ng["final_corrupted_macro_iou"],
            "nogate_clean": ng["clean_iou"],
            "gated_iou": g["final_corrupted_macro_iou"],
            "gated_clean": g["clean_iou"],
            "tta4_r1_iou": tta.get("final_corrupted_macro_iou"),
            "tta4_r1_clean": tta.get("clean_iou"),
            "tta4_r1_bf1": tta.get("final_corrupted_boundary_f1_2px"),
            "tta4_rgb_iou": tta.get("rgb_only_iou"),
            "shift": bm.get("shift", {}).get("final_iou"),
            "partial": bm.get("partial", {}).get("final_iou"),
            "missing": bm.get("missing", {}).get("final_iou"),
            "mixed": bm.get("mixed", {}).get("final_iou"),
            "tta4_net_removed": tta.get("corrupted_net_errors_removed"),
            "tta4_edit_precision": tta.get("corrupted_edit_precision"),
        })
out = runs_dir / "m4_wave2_summary_20261201.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("汇总完成:", out)
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
