#!/usr/bin/env bash
# GPU 1 下游屋顶分割实用价值验证队列（严格仅占 GPU 1，严禁触碰 GPU 0）：
#   自动接力在 `x3_bonai1024_and_official_test` 守护队列 (WAIT_PID=1571044) 之后启动！
#   采用严格三方地理不重叠划分（零泄题/零记忆）：
#     - 纠错器训练域：BONAI development_train (2,412 图 / 201 瓦片组)
#     - 下游分割训练/早停域：BONAI 未见 development_val (480 训 + 96 验 / 48 瓦片组)
#     - 最终盲测域：BONAI official_test (300 图 / 66 瓦片组, verified roof_mask)
#   同时完整运行实验 A（~75% 错标清洗闭环）+ 实验 B（100% 原 BONAI 纠错无害/提质验证 + Top-16 差异可视化）！
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"

BASE="/home/sxzx409/roof_correction/lightweight"
SUITE_ROOT="${SUITE_ROOT:-$BASE/downstream_seg_utility_20261229}"
CODE_DIR="$SUITE_ROOT/code"
BONAI_WS="/home/sxzx409/roof_datasets_20261202/bonai_workspace"
RESNET50_CKPT="/home/sxzx409/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
PY="/home/sxzx409/miniconda3/envs/cugmine/bin/python"
WAIT_PID="${WAIT_PID:-1571044}"

mkdir -p "$SUITE_ROOT/logs" "$SUITE_ROOT/runs" "$SUITE_ROOT/labels"

echo "============================================================"
echo ">>> [GPU1 Downstream Seg Utility Queue] Armed at $(date)"
echo ">>> Waiting for X3+OfficialTest relay PID=${WAIT_PID} and GPU 1 idle..."
echo "============================================================"

if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 30
  done
  echo ">>> [RELAY] PID=$WAIT_PID exited at $(date), checking GPU 1 memory..."
fi
while true; do
  GPU1_MEM="$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  if [[ "${GPU1_MEM:-99999}" -lt 2000 ]]; then
    echo ">>> [RELAY] GPU 1 idle (${GPU1_MEM} MiB), starting Downstream Seg Utility Suite at $(date)!"
    break
  fi
  sleep 20
done

SCRIPT="$CODE_DIR/downstream_seg_exp.py"

run_arm_fallback() {
  local arm="$1"
  local src="$2"
  local corr="$3"
  if [[ -f "$SUITE_ROOT/runs/$arm/final_report.json" ]]; then
    echo ">>> [SKIP $arm] final_report.json exists ($(date))"
    return 0
  fi
  local ok=0
  for BS in 8 4 2; do
    echo ">>> [START $arm] src=$src corr=$corr bs=$BS ($(date))"
    if "$PY" "$SCRIPT" \
        --arm "$arm" --base-source "$src" --corrector "$corr" \
        --work-root "$SUITE_ROOT" --bonai-ws "$BONAI_WS" --resnet50-ckpt "$RESNET50_CKPT" \
        --bs "$BS" --eff-batch 16 --lr 2e-4 --min-epochs 15 --patience 8 --max-epochs 40 \
        > "$SUITE_ROOT/logs/${arm}.log" 2>&1; then
      ok=1
      break
    else
      rc=$?
      if grep -qi "out of memory\|CUDA out of memory" "$SUITE_ROOT/logs/${arm}.log" 2>/dev/null; then
        echo ">>> [OOM RETRY $arm] bs=$BS OOM, retrying smaller batch ($(date))"
        rm -f "$SUITE_ROOT/runs/$arm/history.jsonl" "$SUITE_ROOT/runs/$arm/best.pt"
        continue
      else
        echo ">>> [WARN $arm] non-OOM exit rc=$rc (see $SUITE_ROOT/logs/${arm}.log), continuing remaining arms..."
        return 0
      fi
    fi
  done
  if [[ "$ok" -eq 1 ]]; then
    echo ">>> [DONE $arm] ($(date))"
  fi
}

# 先跑 A5_orig_100_oracle（生成标准原标注缓存，供 Exp B 差异拼图直接对比！）
run_arm_fallback "A5_orig_100_oracle"    "orig_100" "none"

# 实验 A：~75% 错标训练集 -> 纠错清洗 -> 纯 RGB 分割再训练对比
run_arm_fallback "A1_noisy_75"           "noisy_75" "none"
run_arm_fallback "A2_cascadepsp_cleaned" "noisy_75" "cascadepsp"
run_arm_fallback "A3_x3_cleaned"         "noisy_75" "x3"
run_arm_fallback "A4_best_omni_cleaned"  "noisy_75" "best_omni"

# 实验 B：100% 原 BONAI 标注 -> 经本文纠错模型精修 -> 纯 RGB 分割再训练 + Top-16 差异可视化
run_arm_fallback "B1_orig_refined_x3"    "orig_100" "x3"
run_arm_fallback "B2_orig_refined_omni"  "orig_100" "best_omni"

# 汇总生成 JSON + Markdown 总表
"$PY" "$SCRIPT" --work-root "$SUITE_ROOT" --summarize > "$SUITE_ROOT/logs/summarize.log" 2>&1

echo "============================================================"
echo ">>> [ALL DONE] Downstream Seg Utility Suite finished at $(date)!"
echo ">>> Report: $SUITE_ROOT/DOWNSTREAM_SEG_REPORT.md"
echo "============================================================"
