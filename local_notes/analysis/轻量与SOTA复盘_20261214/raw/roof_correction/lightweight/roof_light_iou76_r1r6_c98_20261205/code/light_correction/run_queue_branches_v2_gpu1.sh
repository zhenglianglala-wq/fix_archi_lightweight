#!/usr/bin/env bash
# 严格单卡 GPU 1 三数据集联合训练 (~76% 输入交并比) 精简冲顶队列：
#   R6 冠军三库联训 -> Branch A-v2 -> Branch B-v2 -> Branch D-v2 -> Branch E-v2（已删除低 ROI 的 Branch C）
# 训练数据：BONAI (4824) + WHU (1600/ep) + Inria (1600/ep) = 8024 样本/轮，三库输入交并比统一 ~76-78%
# 评测数据：BONAI 1024 + WHU 512 + Inria 1024 全三库审核 + 99% IoU 交付曲线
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
SAM_REPO="${SAM_REPO:-/home/sxzx409/roof_sota_bench_20261202/repos/SAMRefiner}"
SAM_CKPT="${SAM_CKPT:-/home/sxzx409/roof_sota_bench_20261202/weights/sam_vit_b_01ec64.pth}"

export VMAMBA_VENDOR_DIR="${VMAMBA_VENDOR_DIR:-/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models}"
export CC="${CC:-/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc}"
export PYTHONPATH="$BASE/code:${PYTHONPATH:-}"

mkdir -p "$BASE/logs" "$BASE/runs" "$BASE/phys3d_cache" "$BASE/teacher_cache_e6"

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
]
rows = []
for name in order:
    fp = base / 'runs' / name / 'final_report.json'
    if not fp.exists():
        continue
    d = json.loads(fp.read_text(encoding='utf-8'))
    b = d.get('audit_1024_mild85_gated') or {}
    bn = d.get('audit_1024_mild85_nogate') or {}
    bt = d.get('audit_1024_mild85_r1_nogate_tta4') or {}
    w = d.get('audit_whu_512_mild85_gated') or {}
    i = d.get('audit_inria_1024_mild85_gated') or {}
    s3 = d.get('summary_3datasets') or {}
    lat = d.get('latency_1024_bf16') or {}
    bm = b.get('by_mode') or {}
    orc = (d.get('oracle_99_delivery_curve_tta') or d.get('oracle_99_delivery_curve') or {}).get('min_review_pct_for_target_iou') or {}
    def pct(v): return round(float(v or 0.0) * 100.0, 2)
    rows.append({
        'run_name': name,
        'parent_base': d.get('parent_base') or d.get('branch') or '',
        'params_m': round(d.get('total_parameters', 0) / 1e6, 2),
        'r1_ms': lat.get('round1_median_ms'),
        'r2_ms': lat.get('round2_median_ms'),
        'bonai_init': pct(b.get('initial_corrupted_macro_iou')),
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
        'review_pct_for_90_95_98_99': orc if orc else None,
    })
(base / 'queue_summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(f'=== UPDATED 3DS JOINT-TRAIN + BRANCH V2 SUMMARY ({len(rows)} completed) ===', flush=True)
PYEOF
}

echo "=== [GPU1 3DS JOINT-TRAIN (~76% IoU) QUEUE START: R6-3DS -> A-v2 -> B-v2 -> D-v2 -> E-v2] $(date) ==="

# 0. R6 冠军架构三数据集联合训练（BONAI+WHU+Inria ~76% 输入，冲击 90%+ 三库标杆）
R6_CFG="$BASE/resolved_configs/r6_plus_o4_dysample.json"
if [ ! -f "$R6_CFG" ]; then
  R6_CFG="$BASE/code/light_correction/configs/r6_plus_o4_dysample.json"
fi
if [ ! -f "$BASE/runs/r6_champion_3ds_train/final_report.json" ]; then
  echo ">>> [0/4 R6-3DS] R6 Champion 3-Dataset Joint Training started at $(date)"
  "$PY" "$BASE/code/light_correction/train_lite.py" \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$R6_CFG" \
    --multi-data-manifest "$MANIFEST" \
    --pretrained-file "$PRETRAINED" \
    --input-mode mild85 \
    --run-name r6_champion_3ds_train \
    > "$BASE/logs/r6_champion_3ds_train.log" 2>&1
  echo ">>> [DONE R6-3DS] finished at $(date)"
  summarize_all
fi

# 1. Branch A-v2 (3DS): s4 提速 2.6x + 三库显式刚体偏移直接监督 + FrameField + R6 底座
if [ ! -f "$BASE/runs/branch_a_inst_poly_v2_3ds/final_report.json" ]; then
  echo ">>> [1/4 Branch A-v2 3DS] Instance Rigid Reg (Explicit Shift GT) + FrameField started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch a \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_a_inst_poly.json" \
    --pretrained-file "$PRETRAINED" \
    --multi-data-manifest "$MANIFEST" \
    --run-name branch_a_inst_poly_v2_3ds \
    > "$BASE/logs/branch_a_inst_poly_v2_3ds.log" 2>&1
  echo ">>> [DONE Branch A-v2 3DS] finished at $(date)"
  summarize_all
fi

# 2. Branch B-v2 (3DS): SAM TwoWay Prompt + SAM ViT-B 512 边界蒸馏 + R6 底座
if [ ! -f "$BASE/runs/branch_b_prompt_sam_v2_3ds/final_report.json" ]; then
  echo ">>> [2/4 Branch B-v2 3DS] Prompt-SAM TwoWay + SAM ViT-B Distill started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch b \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_b_prompt_sam.json" \
    --pretrained-file "$PRETRAINED" \
    --multi-data-manifest "$MANIFEST" \
    --sam-repo "$SAM_REPO" \
    --sam-checkpoint "$SAM_CKPT" \
    --run-name branch_b_prompt_sam_v2_3ds \
    > "$BASE/logs/branch_b_prompt_sam_v2_3ds.log" 2>&1
  echo ">>> [DONE Branch B-v2 3DS] finished at $(date)"
  summarize_all
fi

# 3. Prep Branch D-v2: BONAI 3D 偏移矢量 + 精度线 e6_o4_accept 软标签导出
if [ ! -f "$BASE/phys3d_cache/phys3d_index.json" ] && [ -d "$BONAI_ROOT" ]; then
  echo ">>> [Prep Branch D-v2] Building BONAI 3D offset & facade cache..."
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
  echo ">>> [Prep Branch D-v2] Exporting accuracy teacher soft probs ($TEACHER_CKPT)..."
  "$ACC_PY" "$BASE/code/light_correction/export_teacher_probs.py" \
    --acc-code-dir "$ACC_BASE/code" \
    --checkpoint "$TEACHER_CKPT" \
    --config "$TEACHER_CFG" \
    --cache "$CACHE" \
    --bonai-root "$BONAI_ROOT" \
    --out-dir "$BASE/teacher_cache_e6" \
    > "$BASE/logs/prep_teacher_cache_e6.log" 2>&1 || true
fi

# 4. Branch D-v2 (3DS): BONAI 3D 偏移矢量 + 纯立面负类 + 精度线 e6 蒸馏 + 三库联训（0 推理开销）
if [ ! -f "$BASE/runs/branch_d_phys3d_distill_v2_3ds/final_report.json" ]; then
  echo ">>> [3/4 Branch D-v2 3DS] 3D Offset Physics + e6 Distill + 3DS Joint Train started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch d \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_d_phys3d_distill.json" \
    --pretrained-file "$PRETRAINED" \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --teacher-dir "$BASE/teacher_cache_e6" \
    --run-name branch_d_phys3d_distill_v2_3ds \
    > "$BASE/logs/branch_d_phys3d_distill_v2_3ds.log" 2>&1
  echo ">>> [DONE Branch D-v2 3DS] finished at $(date)"
  summarize_all
fi

# 5. Branch E-v2 (3DS): 三库联训 SparseROI2xRefiner + 正交多分支集成 + 三库 99% IoU 交付曲线
if [ ! -f "$BASE/runs/branch_e_triage_zoom_99_v2_3ds/final_report.json" ]; then
  ENS_RUNS="$BASE/runs/r6_champion_3ds_train,$BASE/runs/branch_a_inst_poly_v2_3ds,$BASE/runs/branch_b_prompt_sam_v2_3ds,$BASE/runs/branch_d_phys3d_distill_v2_3ds"
  echo ">>> [4/4 Branch E-v2 3DS] 3DS SparseROI2xRefiner + Orthogonal Ensemble + 99% Curve started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch e \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_e_triage_zoom_99.json" \
    --multi-data-manifest "$MANIFEST" \
    --ensemble-runs "$ENS_RUNS" \
    --run-name branch_e_triage_zoom_99_v2_3ds \
    > "$BASE/logs/branch_e_triage_zoom_99_v2_3ds.log" 2>&1
  echo ">>> [DONE Branch E-v2 3DS] finished at $(date)"
  summarize_all
fi

echo "=== [GPU1 3DS JOINT-TRAIN + BRANCH V2 QUEUE ALL DONE] $(date) ==="
