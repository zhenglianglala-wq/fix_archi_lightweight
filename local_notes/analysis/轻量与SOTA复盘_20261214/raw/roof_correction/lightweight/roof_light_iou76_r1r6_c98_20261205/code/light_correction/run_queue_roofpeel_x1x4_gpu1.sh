#!/usr/bin/env bash
# 严格单卡 GPU 1 RoofPeel-BoxSDF (X1 -> X2 -> X3 -> X4) 三数据集联合训练接力队列
# 训练数据：BONAI (4824) + WHU (1600/ep) + Inria (1600/ep) = 8024 样本/轮，三库输入交并比统一 ~76-78%
# 评测数据：BONAI 1024 + WHU 512 + Inria 1024 全三库独立审核 + 99% IoU 交付曲线 + 1024 BF16 延迟
# 严禁占用 GPU 0 或干扰其他队列！
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

BASE="${BASE:-/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205}"
CACHE="${CACHE:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1}"
BONAI_ROOT="${BONAI_ROOT:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/屋顶纠错迁移包_20261028_多轮训练版/architecture/datasets/BONAI}"
MANIFEST="${MANIFEST:-/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json}"
PY="${PY:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python}"
ACC_PY="${ACC_PY:-/home/sxzx409/miniconda3/envs/cug_overlock/bin/python}"
ACC_BASE="${ACC_BASE:-/home/sxzx409/roof_correction/accuracy/roof_overlock_dino_mid76_20261203}"
PRETRAINED="${PRETRAINED:-/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth}"
WAIT_PID="${WAIT_PID:-}"

export VMAMBA_VENDOR_DIR="${VMAMBA_VENDOR_DIR:-/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models}"
export CC="${CC:-/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc}"
export PYTHONPATH="$BASE/code:${PYTHONPATH:-}"

mkdir -p "$BASE/logs" "$BASE/runs" "$BASE/phys3d_cache" "$BASE/teacher_cache_e6"

if [ -n "$WAIT_PID" ]; then
  echo ">>> [RoofPeel-BoxSDF Queue] Waiting for PID $WAIT_PID to finish before starting X1... ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 2
  done
  echo ">>> [RoofPeel-BoxSDF Queue] PID $WAIT_PID exited at $(date), launching immediately!"
fi

summarize_all() {
  "$PY" - "$BASE" <<'PYEOF'
import json, sys
from pathlib import Path

base = Path(sys.argv[1])
order = [
    'r1_v3_fast_base',
    'r2_plus_o3',
    'r3_plus_shiftwarp',
    'r4_plus_o1v2',
    'r5_plus_o2fg',
    'r6_plus_o4_dysample',
    'r6_champion_3ds_train',
    'branch_a_inst_poly_v2_3ds',
    'branch_b_prompt_sam_v2_3ds',
    'branch_d_phys3d_distill_v2_3ds',
    'branch_e_triage_zoom_99_v2_3ds',
    'roofpeel_x1_peel_recover',
    'roofpeel_x2_box_phasecorr',
    'roofpeel_x3_full_boxsdf',
    'roofpeel_x4_phys3d_distill',
]
rows = []
for name in order:
    fp = base / 'runs' / name / 'final_report.json'
    if not fp.exists():
        continue
    d = json.loads(fp.read_text(encoding='utf-8'))
    b = d.get('audit_1024_mild85_gated') or {}
    bt = d.get('audit_1024_mild85_r1_nogate_tta4') or {}
    w = d.get('audit_whu_512_mild85_gated') or {}
    i = d.get('audit_inria_1024_mild85_gated') or {}
    s3 = d.get('summary_3datasets') or {}
    lat = d.get('latency_1024_bf16') or {}
    bm = b.get('by_mode') or {}
    orc = (d.get('oracle_99_delivery_curve') or {}).get('min_review_pct_for_target_iou') or {}
    def pct(v): return round(float(v or 0.0) * 100.0, 2)
    rows.append({
        'run_name': name,
        'branch': d.get('branch') or d.get('parent_base') or '',
        'params_m': round(d.get('total_parameters', 0) / 1e6, 2),
        'r1_ms': lat.get('round1_median_ms'),
        'r2_ms': lat.get('round2_median_ms'),
        'bonai_gated': pct(b.get('final_corrupted_macro_iou')),
        'bonai_tta': pct(bt.get('final_corrupted_macro_iou')),
        'bonai_clean': pct(b.get('clean_iou')),
        'bonai_rgb': pct(b.get('rgb_only_iou')),
        'bonai_shift': pct((bm.get('shift') or {}).get('final_iou')),
        'bonai_partial': pct((bm.get('partial') or {}).get('final_iou')),
        'bonai_missing': pct((bm.get('missing') or {}).get('final_iou')),
        'whu_gated': pct(w.get('final_corrupted_macro_iou')),
        'whu_clean': pct(w.get('clean_iou')),
        'inria_gated': pct(i.get('final_corrupted_macro_iou')),
        'inria_clean': pct(i.get('clean_iou')),
        '3ds_gated': pct(s3.get('mild85_gated_macro_iou')),
        '3ds_clean': pct(s3.get('clean_macro_iou')),
        'review_pct_for_target_iou': orc if orc else None,
    })
(base / 'queue_summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(f'=== UPDATED ROOFPEEL-BOXSDF 3DS SUMMARY ({len(rows)} completed) ===', flush=True)
PYEOF
}

echo "=== [GPU1 ROOFPEEL-BOXSDF 3DS QUEUE START: X1 -> X2 -> X3 -> X4] $(date) ==="

# 1. X1: 两层软背景剥离 + 全图整栋自监督找回 + 对象级 O3 范例门控（优先从 3DS 冠军 Branch B 热启动共享骨干）
if [ ! -f "$BASE/runs/roofpeel_x1_peel_recover/final_report.json" ]; then
  INIT_X1=""
  if [ -f "$BASE/runs/branch_b_prompt_sam_v2_3ds/best.pt" ]; then
    INIT_X1="$BASE/runs/branch_b_prompt_sam_v2_3ds/best.pt"
  elif [ -f "$BASE/runs/r6_champion_3ds_train/best.pt" ]; then
    INIT_X1="$BASE/runs/r6_champion_3ds_train/best.pt"
  fi
  echo ">>> [1/4 RoofPeel-X1] Two-Layer Soft Background Peel + Whole-Roof Recovery started at $(date)"
  "$PY" "$BASE/code/light_correction/train_roofpeel.py" \
    --stage x1 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/roofpeel_x1.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_X1:+--init-from "$INIT_X1"} \
    --multi-data-manifest "$MANIFEST" \
    --run-name roofpeel_x1_peel_recover \
    > "$BASE/logs/roofpeel_x1_peel_recover.log" 2>&1
  echo ">>> [DONE RoofPeel-X1] finished at $(date)"
  summarize_all
fi

# 2. X2: X1 + 2.5x 外扩框 + 可微 2D FFT 相位相关刚性锁位 + 三通道邻居消歧 + 1.25x 紧致框收缩
if [ ! -f "$BASE/runs/roofpeel_x2_box_phasecorr/final_report.json" ]; then
  INIT_X2=""
  if [ -f "$BASE/runs/roofpeel_x1_peel_recover/best.pt" ]; then
    INIT_X2="$BASE/runs/roofpeel_x1_peel_recover/best.pt"
  elif [ -f "$BASE/runs/r6_champion_3ds_train/best.pt" ]; then
    INIT_X2="$BASE/runs/r6_champion_3ds_train/best.pt"
  fi
  echo ">>> [2/4 RoofPeel-X2] 2.5x Box + 2D FFT PhaseCorr + Neighbor Disambiguation started at $(date)"
  "$PY" "$BASE/code/light_correction/train_roofpeel.py" \
    --stage x2 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/roofpeel_x2.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_X2:+--init-from "$INIT_X2"} \
    --multi-data-manifest "$MANIFEST" \
    --run-name roofpeel_x2_box_phasecorr \
    > "$BASE/logs/roofpeel_x2_box_phasecorr.log" 2>&1
  echo ">>> [DONE RoofPeel-X2] finished at $(date)"
  summarize_all
fi

# 3. X3: X2 + 1.25x 紧致框原分辨率截断 SDF 轮廓校准（窄带 Smooth-L1 + 零等值线软 IoU + Eikonal + 对象级接受）
if [ ! -f "$BASE/runs/roofpeel_x3_full_boxsdf/final_report.json" ]; then
  INIT_X3=""
  if [ -f "$BASE/runs/roofpeel_x2_box_phasecorr/best.pt" ]; then
    INIT_X3="$BASE/runs/roofpeel_x2_box_phasecorr/best.pt"
  elif [ -f "$BASE/runs/roofpeel_x1_peel_recover/best.pt" ]; then
    INIT_X3="$BASE/runs/roofpeel_x1_peel_recover/best.pt"
  fi
  echo ">>> [3/4 RoofPeel-X3] Full RoofPeel-BoxSDF (1.25x Tight Box Native Truncated SDF) started at $(date)"
  "$PY" "$BASE/code/light_correction/train_roofpeel.py" \
    --stage x3 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/roofpeel_x3.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_X3:+--init-from "$INIT_X3"} \
    --multi-data-manifest "$MANIFEST" \
    --run-name roofpeel_x3_full_boxsdf \
    > "$BASE/logs/roofpeel_x3_full_boxsdf.log" 2>&1
  echo ">>> [DONE RoofPeel-X3] finished at $(date)"
  summarize_all
fi

# 4. Prep X4: BONAI 3D 偏移矢量 + 纯立面缓存 + 精度线 e6_o4_accept 软标签导出
if [ ! -f "$BASE/phys3d_cache/phys3d_index.json" ] && [ -d "$BONAI_ROOT" ]; then
  echo ">>> [Prep X4] Building BONAI 3D offset & facade cache..."
  "$PY" "$BASE/code/light_correction/build_phys3d_cache.py" \
    --bonai-root "$BONAI_ROOT" \
    --out-dir "$BASE/phys3d_cache" \
    > "$BASE/logs/prep_phys3d_cache.log" 2>&1 || true
fi

TEACHER_CKPT="$ACC_BASE/runs/e6_o4_accept/best.pt"
TEACHER_CFG="$ACC_BASE/runs/e6_o4_accept/config_used.json"
if [ ! -f "$TEACHER_CKPT" ]; then
  TEACHER_CKPT="$ACC_BASE/runs/e1_overlock_dino/best.pt"
  TEACHER_CFG="$ACC_BASE/runs/e1_overlock_dino/config_used.json"
fi
if [ ! -f "$BASE/teacher_cache_e6/teacher_index.json" ] && [ -x "$ACC_PY" ] && [ -f "$TEACHER_CKPT" ]; then
  echo ">>> [Prep X4] Exporting accuracy teacher soft probs ($TEACHER_CKPT)..."
  "$ACC_PY" "$BASE/code/light_correction/export_teacher_probs.py" \
    --acc-code-dir "$ACC_BASE/code" \
    --checkpoint "$TEACHER_CKPT" \
    --config "$TEACHER_CFG" \
    --cache "$CACHE" \
    --bonai-root "$BONAI_ROOT" \
    --out-dir "$BASE/teacher_cache_e6" \
    > "$BASE/logs/prep_teacher_cache_e6.log" 2>&1 || true
fi

# 5. X4: X3 + BONAI 3D 屋顶-地基物理辅助监督 + 精度线 e6_o4_accept 跨线蒸馏（0 新增推理开销）
if [ ! -f "$BASE/runs/roofpeel_x4_phys3d_distill/final_report.json" ]; then
  INIT_X4=""
  if [ -f "$BASE/runs/roofpeel_x3_full_boxsdf/best.pt" ]; then
    INIT_X4="$BASE/runs/roofpeel_x3_full_boxsdf/best.pt"
  fi
  echo ">>> [4/4 RoofPeel-X4] RoofPeel-BoxSDF + Phys3D Offset/Facade + e6 Distill started at $(date)"
  "$PY" "$BASE/code/light_correction/train_roofpeel.py" \
    --stage x4 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/roofpeel_x4.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_X4:+--init-from "$INIT_X4"} \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --teacher-dir "$BASE/teacher_cache_e6" \
    --run-name roofpeel_x4_phys3d_distill \
    > "$BASE/logs/roofpeel_x4_phys3d_distill.log" 2>&1
  echo ">>> [DONE RoofPeel-X4] finished at $(date)"
  summarize_all
fi

echo "=== [GPU1 ROOFPEEL-BOXSDF X1-X4 3DS QUEUE ALL DONE] $(date) ==="
