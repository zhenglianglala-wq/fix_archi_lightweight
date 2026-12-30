#!/usr/bin/env bash
# 严格单卡 GPU 1 PureLite-V2 (P1 -> P2 -> P3 -> P4) 纯轻量化三数据集联合训练队列
# 主骨干全程固定 Lite-VMamba-T (15.7M–16.3M)，统一三库输入口径 (BONAI 75.29% / WHU 74.77% / Inria 76.75%)
# 严禁占用 GPU 0 或干扰外部队列！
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
PRETRAINED="${PRETRAINED:-/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth}"

export VMAMBA_VENDOR_DIR="${VMAMBA_VENDOR_DIR:-/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models}"
export CC="${CC:-/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc}"
export PYTHONPATH="$BASE/code:${PYTHONPATH:-}"

mkdir -p "$BASE/logs" "$BASE/runs" "$BASE/phys3d_cache"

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
    'p1_peel_prompt_phys3d',
    'p2_blank_whole_recover',
    'p3_box25_phasecorr_sdf',
    'p4_multiscale_768_ft',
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
        'review_pct_for_target_iou': orc if orc else None,
    })
(base / 'queue_summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(f'=== UPDATED PURELITE-V2 3DS SUMMARY ({len(rows)} completed) ===', flush=True)
PYEOF
}

# 刷新干净汇总表（剔除已清理记录）
summarize_all

# 确保 BONAI 公开多边形 3D 几何缓存已就绪
if [ ! -f "$BASE/phys3d_cache/phys3d_index.json" ] && [ -d "$BONAI_ROOT" ]; then
  echo ">>> [Prep Phys3D] Building BONAI public 3D offset & facade polygon cache..."
  "$PY" "$BASE/code/light_correction/build_phys3d_cache.py" \
    --bonai-root "$BONAI_ROOT" \
    --out-dir "$BASE/phys3d_cache" \
    > "$BASE/logs/prep_phys3d_cache.log" 2>&1 || true
fi

echo "=== [GPU1 PURELITE-V2 3DS QUEUE START: P1 -> P2 -> P3 -> P4] $(date) ==="

# 1. P1: 两层软背景剥离 + 轻量双向 Prompt 交叉注意力 + BONAI 公开 3D 几何辅助
if [ ! -f "$BASE/runs/p1_peel_prompt_phys3d/final_report.json" ]; then
  INIT_P1=""
  if [ -f "$BASE/runs/p1_peel_prompt_phys3d/best.pt" ]; then
    INIT_P1="$BASE/runs/p1_peel_prompt_phys3d/best.pt"
  elif [ -f "$BASE/runs/r6_champion_3ds_train/best.pt" ]; then
    INIT_P1="$BASE/runs/r6_champion_3ds_train/best.pt"
  fi
  echo ">>> [1/4 PureLite-P1] Two-Layer Soft Peeling + Pure TwoWay Prompt + Public Phys3D started at $(date)"
  "$PY" "$BASE/code/light_correction/train_purelite.py" \
    --stage p1 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/purelite_p1.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_P1:+--init-from "$INIT_P1"} \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --run-name p1_peel_prompt_phys3d \
    > "$BASE/logs/p1_peel_prompt_phys3d.log" 2>&1
  echo ">>> [DONE PureLite-P1] finished at $(date)"
  summarize_all
fi

# 2. P2: P1 + 全图整栋随机抹除自监督找回 + O3 范例对象级门控
if [ ! -f "$BASE/runs/p2_blank_whole_recover/final_report.json" ]; then
  INIT_P2=""
  if [ -f "$BASE/runs/p1_peel_prompt_phys3d/best.pt" ]; then
    INIT_P2="$BASE/runs/p1_peel_prompt_phys3d/best.pt"
  elif [ -f "$BASE/runs/r6_champion_3ds_train/best.pt" ]; then
    INIT_P2="$BASE/runs/r6_champion_3ds_train/best.pt"
  fi
  echo ">>> [2/4 PureLite-P2] Whole-Roof Random Erasure Recovery + Object O3 Gate started at $(date)"
  "$PY" "$BASE/code/light_correction/train_purelite.py" \
    --stage p2 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/purelite_p2.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_P2:+--init-from "$INIT_P2"} \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --run-name p2_blank_whole_recover \
    > "$BASE/logs/p2_blank_whole_recover.log" 2>&1
  echo ">>> [DONE PureLite-P2] finished at $(date)"
  summarize_all
fi

# 3. P3: P2 + 稀疏对象级 2.5x 框 2D FFT 相位相关锁位（三通道邻居消歧）-> 1.25x 紧致框截断 SDF
if [ ! -f "$BASE/runs/p3_box25_phasecorr_sdf/final_report.json" ]; then
  INIT_P3=""
  if [ -f "$BASE/runs/p2_blank_whole_recover/best.pt" ]; then
    INIT_P3="$BASE/runs/p2_blank_whole_recover/best.pt"
  elif [ -f "$BASE/runs/p1_peel_prompt_phys3d/best.pt" ]; then
    INIT_P3="$BASE/runs/p1_peel_prompt_phys3d/best.pt"
  fi
  echo ">>> [3/4 PureLite-P3] Sparse Object 2.5x PhaseCorr + 1.25x TightBox Truncated SDF started at $(date)"
  "$PY" "$BASE/code/light_correction/train_purelite.py" \
    --stage p3 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/purelite_p3.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_P3:+--init-from "$INIT_P3"} \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --run-name p3_box25_phasecorr_sdf \
    > "$BASE/logs/p3_box25_phasecorr_sdf.log" 2>&1
  echo ">>> [DONE PureLite-P3] finished at $(date)"
  summarize_all
fi

# 4. P4: P3 + 多尺度缩放增强 (0.78x-1.22x) + 768x768 高清短程微调（消除 512->1024 尺度退化，0 推理增量）
if [ ! -f "$BASE/runs/p4_multiscale_768_ft/final_report.json" ]; then
  INIT_P4=""
  if [ -f "$BASE/runs/p3_box25_phasecorr_sdf/best.pt" ]; then
    INIT_P4="$BASE/runs/p3_box25_phasecorr_sdf/best.pt"
  fi
  echo ">>> [4/4 PureLite-P4] Multi-Scale Zoom + 768x768 High-Res Fine-Tune started at $(date)"
  "$PY" "$BASE/code/light_correction/train_purelite.py" \
    --stage p4 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/purelite_p4.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_P4:+--init-from "$INIT_P4"} \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --run-name p4_multiscale_768_ft \
    > "$BASE/logs/p4_multiscale_768_ft.log" 2>&1
  echo ">>> [DONE PureLite-P4] finished at $(date)"
  summarize_all
fi

echo "=== [GPU1 PURELITE-V2 P1-P4 3DS QUEUE ALL DONE] $(date) ==="
