#!/usr/bin/env bash
# 严格单卡 GPU 1 PureLite-V2 续排接力队列：P5 (M1双层FFT) -> P6 (M2实例零误伤门控+M4风格FiLM) -> P7 (M5异构R2+768多尺度)
# 静默守护 P1-P4 队列进程 (WAIT_PID)，在其结束后无缝启动，零干扰 GPU 0！
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

BASE="${BASE:-/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205}"
CACHE="${CACHE:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1}"
MANIFEST="${MANIFEST:-/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_train_eval/whu_inria_train_eval_manifest.json}"
PY="${PY:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python}"
PRETRAINED="${PRETRAINED:-/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth}"
WAIT_PID="${WAIT_PID:-}"

export VMAMBA_VENDOR_DIR="${VMAMBA_VENDOR_DIR:-/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models}"
export CC="${CC:-/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc}"
export PYTHONPATH="$BASE/code:${PYTHONPATH:-}"

mkdir -p "$BASE/logs" "$BASE/runs"

if [ -n "$WAIT_PID" ]; then
  echo ">>> [PureLite P5-P7 Relay] Waiting for P1-P4 queue PID $WAIT_PID to finish... ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 5
  done
  echo ">>> [PureLite P5-P7 Relay] PID $WAIT_PID exited at $(date), launching P5 -> P6 -> P7!"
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
    'p1_peel_prompt_phys3d',
    'p2_blank_whole_recover',
    'p3_box25_phasecorr_sdf',
    'p4_multiscale_768_ft',
    'p5_dual_fft_shift_align',
    'p6_obj_gate_style_film',
    'p7_hetero_r2_ms768',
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
        'bonai_edit_prec': pct(b.get('corrupted_edit_precision')),
        'whu_gated': pct(w.get('final_corrupted_macro_iou')),
        'whu_clean': pct(w.get('clean_iou')),
        'inria_gated': pct(i.get('final_corrupted_macro_iou')),
        'inria_clean': pct(i.get('clean_iou')),
        '3ds_gated': pct(s3.get('mild85_gated_macro_iou')),
        '3ds_clean': pct(s3.get('clean_macro_iou')),
        'review_pct_for_target_iou': orc if orc else None,
    })
(base / 'queue_summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(f'=== UPDATED PURELITE-V2 P1-P7 SUMMARY ({len(rows)} completed) ===', flush=True)
PYEOF
}

echo "=== [GPU1 PURELITE-V2 RELAY START: P5 -> P6 -> P7] $(date) ==="

# 5. P5 (M1): 整图 + 实例双层 2D FFT 刚性配准（专攻 shift 76.88%）
if [ ! -f "$BASE/runs/p5_dual_fft_shift_align/final_report.json" ]; then
  INIT_P5=""
  for cand in p4_multiscale_768_ft p3_box25_phasecorr_sdf p2_blank_whole_recover p1_peel_prompt_phys3d r6_champion_3ds_train; do
    if [ -f "$BASE/runs/$cand/best.pt" ]; then
      INIT_P5="$BASE/runs/$cand/best.pt"
      break
    fi
  done
  echo ">>> [5/7 PureLite-P5] M1 Dual-Layer (Global+Instance) 2D FFT Shift Align started at $(date)"
  "$PY" "$BASE/code/light_correction/train_purelite.py" \
    --stage p5 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/purelite_p5.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_P5:+--init-from "$INIT_P5"} \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --run-name p5_dual_fft_shift_align \
    > "$BASE/logs/p5_dual_fft_shift_align.log" 2>&1
  echo ">>> [DONE PureLite-P5] finished at $(date)"
  summarize_all
fi

# 6. P6 (M2 + M4): 动作解耦实例级完好建筑零误伤门控 + 无参考成像风格 FiLM 路由
if [ ! -f "$BASE/runs/p6_obj_gate_style_film/final_report.json" ]; then
  INIT_P6=""
  for cand in p5_dual_fft_shift_align p4_multiscale_768_ft p3_box25_phasecorr_sdf r6_champion_3ds_train; do
    if [ -f "$BASE/runs/$cand/best.pt" ]; then
      INIT_P6="$BASE/runs/$cand/best.pt"
      break
    fi
  done
  echo ">>> [6/7 PureLite-P6] M2 Action-Disentangled Clean-Lock Gate + M4 Style FiLM started at $(date)"
  "$PY" "$BASE/code/light_correction/train_purelite.py" \
    --stage p6 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/purelite_p6.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_P6:+--init-from "$INIT_P6"} \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --run-name p6_obj_gate_style_film \
    > "$BASE/logs/p6_obj_gate_style_film.log" 2>&1
  echo ">>> [DONE PureLite-P6] finished at $(date)"
  summarize_all
fi

# 7. P7 (M5): 异构 Stage-2 残余微移/缺角精修课程 + 768x768 多尺度高清微调
if [ ! -f "$BASE/runs/p7_hetero_r2_ms768/final_report.json" ]; then
  INIT_P7=""
  for cand in p6_obj_gate_style_film p5_dual_fft_shift_align p4_multiscale_768_ft; do
    if [ -f "$BASE/runs/$cand/best.pt" ]; then
      INIT_P7="$BASE/runs/$cand/best.pt"
      break
    fi
  done
  echo ">>> [7/7 PureLite-P7] M5 Hetero R2 Residual Curriculum + 768 Multi-Scale FT started at $(date)"
  "$PY" "$BASE/code/light_correction/train_purelite.py" \
    --stage p7 \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/purelite_p7.json" \
    --pretrained-file "$PRETRAINED" \
    ${INIT_P7:+--init-from "$INIT_P7"} \
    --multi-data-manifest "$MANIFEST" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --run-name p7_hetero_r2_ms768 \
    > "$BASE/logs/p7_hetero_r2_ms768.log" 2>&1
  echo ">>> [DONE PureLite-P7] finished at $(date)"
  summarize_all
fi

echo "=== [GPU1 PURELITE-V2 P5-P7 RELAY ALL DONE] $(date) ==="
