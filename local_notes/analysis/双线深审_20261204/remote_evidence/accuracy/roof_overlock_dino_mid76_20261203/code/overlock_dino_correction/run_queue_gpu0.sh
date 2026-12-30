#!/usr/bin/env bash
set -uo pipefail

# 严格仅占用 GPU 0，绝不触碰 GPU 1（轻量化对话专用）
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

PYTHON_BIN="/home/sxzx409/miniconda3/envs/cug_overlock/bin/python"
WORK_ROOT="/home/sxzx409/roof_correction/accuracy/roof_overlock_dino_mid76_20261203"
CODE_ROOT="${WORK_ROOT}/code"
PYLIBS="/home/sxzx409/roof_backbone2025_20261202/pylibs"
OVERLOCK_VENDOR="/home/sxzx409/roof_backbone2025_20261202/vendor/OverLoCK"
OVERLOCK_PRETRAINED="/home/sxzx409/roof_backbone2025_20261202/weights/overlock_t_in1k_224.pth"
DINOV3_WEIGHT="/home/sxzx409/roof_correction/accuracy/roof_overlock_dino_20261203/weights/dinov3_vits16.pt"
BONAI_CACHE="/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1"
WHU_ROOT="/home/sxzx409/roof_datasets_20261202/WHU"
INRIA_ROOT="/home/sxzx409/roof_datasets_20261202/Inria"

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/region_guard:${PYLIBS}:${OVERLOCK_VENDOR}:${PYTHONPATH:-}"
export OVERLOCK_VENDOR_DIR="${OVERLOCK_VENDOR}"
export OVERLOCK_PRETRAINED_FILE="${OVERLOCK_PRETRAINED}"
export DINOV3_WEIGHT_FILE="${DINOV3_WEIGHT}"

mkdir -p "${WORK_ROOT}/logs" "${WORK_ROOT}/runs"

RUNS=(
  "e1_overlock_dino"
  "e2_o1_birth"
  "e3_o2_center"
  "e4_o3_proto"
  "e5_h1_detail"
  "e6_o4_accept"
)

echo "============================================================"
echo "[$(date '+%F %T')] GPU 0 OverLoCK-T + DINOv3-ViT-S/16 串行队列启动"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "WORK_ROOT=${WORK_ROOT}"
echo "RUNS=${RUNS[*]}"
echo "============================================================"

for NAME in "${RUNS[@]}"; do
  CFG="${CODE_ROOT}/overlock_dino_correction/configs/${NAME}.json"
  LOG="${WORK_ROOT}/logs/${NAME}.log"
  DONE_FLAG="${WORK_ROOT}/runs/${NAME}/final_report.json"

  if [[ -f "${DONE_FLAG}" ]]; then
    echo "[$(date '+%F %T')] [SKIP] ${NAME} 已有 final_report.json，跳过。"
    continue
  fi

  echo "[$(date '+%F %T')] [START] ${NAME} -> ${LOG}"
  "${PYTHON_BIN}" -u "${CODE_ROOT}/overlock_dino_correction/train_overlock_dino.py" \
    --work-root "${WORK_ROOT}" \
    --cache "${BONAI_CACHE}" \
    --config "${CFG}" \
    --run-name "${NAME}" \
    --overlock-vendor-dir "${OVERLOCK_VENDOR}" \
    --overlock-pretrained "${OVERLOCK_PRETRAINED}" \
    --dino-weight "${DINOV3_WEIGHT}" \
    > "${LOG}" 2>&1
  RC=$?
  if [[ ${RC} -eq 0 ]]; then
    echo "[$(date '+%F %T')] [DONE] ${NAME} 完成 (exit=0)"
  else
    echo "[$(date '+%F %T')] [FAIL] ${NAME} 异常退出 (exit=${RC})，继续排队下一项"
  fi
done

echo "[$(date '+%F %T')] GPU 0 串行队列全部处理完毕。"
