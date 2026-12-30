#!/usr/bin/env bash
# GPU 1 自动接力队列（严格仅占 GPU 1，严禁触碰 GPU 0，绝不干扰在跑的 M1→M2 队列）：
#   阶段 0：礼貌等待 M1→M2 守护队列 (WAIT_PID=1554918) 自然结束且 GPU 1 空闲 (<2000 MiB)；
#   阶段 1：确认官方 BONAI 300 张测试集 roof_mask 缓存 (official_test_v1) 就绪；
#   阶段 2：训练纯原生 BONAI 1024×1024 版 X3 (`x3_bonai1024_only`, 11.84M, 零 WHU/Inria 外库稀释)；
#   阶段 3：在官方 BONAI 300 张测试集 (1,500 例, 原生 1024, roof_mask, 锁定 trainval 校准规则零泄题)
#           上一次性统一评测全部 11 个模型：
#           - Backbones: Raw VMamba-T, Raw OverLoCK-T
#           - SOTA: SegRefiner (NeurIPS'23), CRM (CVPR'22), CascadePSP (CVPR'20)
#           - Ablations & X3: HRNet-W18 Blind-RGB, X1 (3DS), X3 (3DS), X3 (Pure BONAI 1024)
#           - NextGen: M1, M2
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"

BASE="/home/sxzx409/roof_correction/lightweight"
SUITE_ROOT="${SUITE_ROOT:-$BASE/x3_bonai1024_and_official_test_20261229}"
CODE_DIR="$SUITE_ROOT/code"
LIGHT_CODE="$BASE/roof_light_iou76_r1r6_c98_20261205/code"
OMNI_CODE="$BASE/omni_v1v2_bonai1024_20261221/code"
BONAI_WS="/home/sxzx409/roof_datasets_20261202/bonai_workspace"
CACHE_TRAINVAL="$BONAI_WS/prepared/native_full_v1"
CACHE_TEST="$BONAI_WS/prepared/official_test_v1"
MANIFEST_BONAI_ONLY="/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/bonai_only_empty_manifest.json"
PHYS3D_DIR="$BASE/roof_light_iou76_r1r6_c98_20261205/phys3d_cache"
PRETRAINED_HRNET_W32="/home/sxzx409/.cache/torch/hub/checkpoints/hrnetv2_w32-dc9eeb4f.pth"
RESNET50_CKPT="/home/sxzx409/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth"

PY_MAIN="/home/sxzx409/miniconda3/envs/cugmine/bin/python"
PY_OVERLOCK="/home/sxzx409/miniconda3/envs/cug_overlock/bin/python"
WAIT_PID="${WAIT_PID:-1554918}"

export ROOF_PROJECT_ROOT="$BONAI_WS"
export VMAMBA_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models"
export OVERLOCK_VENDOR_DIR="/home/sxzx409/roof_backbone2025_20261202/vendor/OverLoCK"
export PYTHONPATH="$CODE_DIR:$CODE_DIR/x3_bonai1024_and_test:$CODE_DIR/bench_ext_sota_20261229:$CODE_DIR/early_cascade_x:$OMNI_CODE:$OMNI_CODE/shared_eval:$BONAI_WS/纠错/代码/region_guard:$BONAI_WS/纠错/代码/iterative_correction:$LIGHT_CODE:$LIGHT_CODE/light_correction:${PYTHONPATH:-}"

mkdir -p "$SUITE_ROOT/logs" "$SUITE_ROOT/runs" "$SUITE_ROOT/official_test_results"

echo "============================================================"
echo ">>> [GPU1 X3-BONAI1024 + Official Test Queue] Armed at $(date)"
echo ">>> Waiting for M1->M2 daemon PID=${WAIT_PID} and GPU 1 idle..."
echo "============================================================"

# 阶段 0：礼貌等待当前 GPU 1 上的 M1->M2 守护队列自然完成且显存释放
if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 30
  done
  echo ">>> [RELAY] PID=$WAIT_PID exited at $(date), checking GPU 1 memory..."
fi
while true; do
  GPU1_MEM="$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  if [[ "${GPU1_MEM:-99999}" -lt 2000 ]]; then
    echo ">>> [RELAY] GPU 1 idle (${GPU1_MEM} MiB), taking over GPU 1 at $(date)!"
    break
  fi
  sleep 20
done

# 阶段 1：确保官方 300 张测试集 roof_mask 缓存就绪
if [[ ! -f "$CACHE_TEST/manifest.json" ]]; then
  echo ">>> [CACHE] Building official_test_v1 cache ($(date))"
  "$PY_MAIN" "$CODE_DIR/x3_bonai1024_and_test/prepare_official_test_cache.py" \
    --bonai-ws "$BONAI_WS" --out-dir "$CACHE_TEST" \
    > "$SUITE_ROOT/logs/prepare_official_test_cache.log" 2>&1
fi
echo ">>> [CACHE OK] $CACHE_TEST/manifest.json ready ($(date))"

# 阶段 2：训练纯原生 BONAI 1024×1024 版 X3 (`x3_bonai1024_only`, 11.84M)
RUN_NAME="x3_bonai1024_only"
if [[ -f "$SUITE_ROOT/runs/$RUN_NAME/final_report.json" ]]; then
  echo ">>> [SKIP $RUN_NAME] final_report.json already exists ($(date))"
else
  echo ">>> [SMOKE $RUN_NAME] Running GPU1 BF16 smoke check ($(date))"
  "$PY_MAIN" "$CODE_DIR/early_cascade_x/train_x.py" \
    --variant x3 \
    --work-root "$SUITE_ROOT/smoke_tmp" \
    --cache "$CACHE_TRAINVAL" \
    --project-root "$BONAI_WS" \
    --multi-data-manifest "$MANIFEST_BONAI_ONLY" \
    --phys3d-dir "$PHYS3D_DIR" \
    --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
    --run-name "smoke_${RUN_NAME}" \
    --functional-test \
    > "$SUITE_ROOT/logs/smoke_${RUN_NAME}.log" 2>&1
  rm -rf "$SUITE_ROOT/smoke_tmp"
  echo ">>> [SMOKE PASS $RUN_NAME] ($(date))"

  OK=0
  for BS in 4 2 1; do
    echo ">>> [START $RUN_NAME] bs_1024=$BS ($(date))"
    if "$PY_MAIN" "$CODE_DIR/early_cascade_x/train_x.py" \
        --variant x3 \
        --work-root "$SUITE_ROOT" \
        --cache "$CACHE_TRAINVAL" \
        --project-root "$BONAI_WS" \
        --multi-data-manifest "$MANIFEST_BONAI_ONLY" \
        --phys3d-dir "$PHYS3D_DIR" \
        --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
        --run-name "$RUN_NAME" \
        --bs-1024 "$BS" --eff-batch 16 --eval-batch-1024 2 \
        --lr 1.5e-4 --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.983 \
        > "$SUITE_ROOT/logs/${RUN_NAME}.log" 2>&1; then
      OK=1
      break
    else
      RC=$?
      if grep -qi "out of memory\|CUDA out of memory" "$SUITE_ROOT/logs/${RUN_NAME}.log" 2>/dev/null; then
        echo ">>> [OOM RETRY $RUN_NAME] bs_1024=$BS OOM (rc=$RC), retrying smaller batch ($(date))"
        rm -f "$SUITE_ROOT/runs/$RUN_NAME/history.jsonl" "$SUITE_ROOT/runs/$RUN_NAME/best.pt"
        continue
      else
        echo ">>> [FAIL $RUN_NAME] non-OOM exit rc=$RC"
        exit "$RC"
      fi
    fi
  done
  if [[ "$OK" -ne 1 ]]; then
    echo ">>> [FAIL $RUN_NAME] exhausted all batch sizes"
    exit 1
  fi
  echo ">>> [DONE $RUN_NAME] ($(date))"
fi

# 阶段 2.5：训练原生 HRNet-W18 基线 + 4 个新增顶会 SOTA（共 3 Backbone + 7 SOTA！）
run_ext_model() {
  local mtype="$1"
  local rname="$2"
  local lr="$3"
  local bs_list="$4"
  if [[ -f "$SUITE_ROOT/runs/$rname/final_report.json" ]]; then
    echo ">>> [SKIP $rname] final_report.json already exists ($(date))"
    return 0
  fi
  local ok=0
  for BS in $bs_list; do
    echo ">>> [START $rname] model=$mtype bs_1024=$BS lr=$lr ($(date))"
    if "$PY_MAIN" "$CODE_DIR/bench_ext_sota_20261229/train_ext_sota.py" \
        --model "$mtype" \
        --work-root "$SUITE_ROOT" \
        --cache "$CACHE_TRAINVAL" \
        --project-root "$BONAI_WS" \
        --pretrained-w32-file "$PRETRAINED_HRNET_W32" \
        --resnet50-ckpt "$RESNET50_CKPT" \
        --run-name "$rname" \
        --bs-1024 "$BS" --eff-batch 16 --eval-batch-1024 2 \
        --lr "$lr" --min-epochs 10 --patience 5 --max-epochs 60 --clean-min-calib 0.983 \
        > "$SUITE_ROOT/logs/${rname}.log" 2>&1; then
      ok=1
      break
    else
      rc=$?
      if grep -qi "out of memory\|CUDA out of memory" "$SUITE_ROOT/logs/${rname}.log" 2>/dev/null; then
        echo ">>> [OOM RETRY $rname] bs_1024=$BS OOM (rc=$rc), retrying smaller batch ($(date))"
        rm -f "$SUITE_ROOT/runs/$rname/history.jsonl" "$SUITE_ROOT/runs/$rname/best.pt"
        continue
      else
        echo ">>> [WARN $rname] non-OOM exit rc=$rc (see $SUITE_ROOT/logs/${rname}.log), continuing remaining models..."
        return 0
      fi
    fi
  done
  if [[ "$ok" -eq 1 ]]; then
    echo ">>> [DONE $rname] ($(date))"
  fi
}

run_ext_model "raw_hrnet_w18"       "raw_hrnet_w18_bonai1024"                  "1.5e-4" "4 2 1"
run_ext_model "sota_pointrend"      "sota_pointrend_cvpr2020_bonai1024"        "1.5e-4" "4 2 1"
run_ext_model "sota_segfix"         "sota_segfix_eccv2020_bonai1024"           "1.5e-4" "4 2 1"
run_ext_model "sota_bpr"            "sota_bpr_cvpr2021_bonai1024"              "2.0e-4" "8 4 2"
run_ext_model "sota_masktransfiner" "sota_masktransfiner_cvpr2022_bonai1024"   "1.5e-4" "4 2 1"

# 阶段 3：官方 BONAI 300 张测试集 (1,500 例, 原生 1024, roof_mask) 统一盲测全部 16 个模型
EVAL_SCRIPT="$CODE_DIR/x3_bonai1024_and_test/eval_official_test_suite.py"
OUT_DIR="$SUITE_ROOT/official_test_results"

eval_one() {
  local pybin="$1"
  local mkey="$2"
  echo ">>> [OFFICIAL TEST START] $mkey ($(date))"
  if "$pybin" "$EVAL_SCRIPT" \
      --model-key "$mkey" \
      --test-cache "$CACHE_TEST" \
      --bonai-ws "$BONAI_WS" \
      --out-dir "$OUT_DIR" \
      --x3-bonai-root "$SUITE_ROOT" \
      > "$SUITE_ROOT/logs/test_${mkey}.log" 2>&1; then
    echo ">>> [OFFICIAL TEST DONE] $mkey ($(date))"
  else
    echo ">>> [OFFICIAL TEST WARN] $mkey failed (see $SUITE_ROOT/logs/test_${mkey}.log), continuing remaining models..."
  fi
}

# Backbones (3: VMamba-T, OverLoCK-T, Raw HRNet-W18)
eval_one "$PY_MAIN" "raw_vmamba_t_3ds"
eval_one "$PY_OVERLOCK" "raw_overlock_t_3ds"
eval_one "$PY_MAIN" "raw_hrnet_w18_bonai1024"
# SOTA (7: SegFix, PointRend, BPR, MaskTransfiner, SegRefiner, CRM, CascadePSP)
eval_one "$PY_MAIN" "sota_segfix_eccv2020_bonai1024"
eval_one "$PY_MAIN" "sota_pointrend_cvpr2020_bonai1024"
eval_one "$PY_MAIN" "sota_bpr_cvpr2021_bonai1024"
eval_one "$PY_MAIN" "sota_masktransfiner_cvpr2022_bonai1024"
eval_one "$PY_MAIN" "sota_segrefiner_neurips2023_3ds"
eval_one "$PY_MAIN" "sota_crm_cvpr2022_3ds"
eval_one "$PY_MAIN" "sota_cascadepsp_cvpr2020_3ds"
# Ablations & X3 (3DS vs Pure BONAI 1024)
eval_one "$PY_MAIN" "breakout_hrnet_polysdf_3ds"
eval_one "$PY_MAIN" "x1_early_cascade_crm_hrnet18"
eval_one "$PY_MAIN" "x3_flow_morph_cascade_hrnet18"
eval_one "$PY_MAIN" "x3_bonai1024_only"
# NextGen Omni M1 & M2 (Pure BONAI 1024)
eval_one "$PY_MAIN" "m1_rigid_sofa_posneg_cascade"
eval_one "$PY_MAIN" "m2_geco_ode_decoupled_cascade"

# 汇总生成 JSON + Markdown 总表
"$PY_MAIN" "$EVAL_SCRIPT" \
  --summarize \
  --out-dir "$OUT_DIR" \
  --x3-bonai-root "$SUITE_ROOT" \
  >> "$SUITE_ROOT/logs/summarize_official_test.log" 2>&1

echo "============================================================"
echo ">>> [ALL DONE] X3-BONAI1024 + Full Official Test Suite finished at $(date)!"
echo ">>> Report: $OUT_DIR/OFFICIAL_TEST_REPORT.md"
echo "============================================================"
