#!/usr/bin/env bash
# 严格单卡 GPU 1 排队脚本：轻量化 R0->R6（clean>=98% 自动熔断消融）+ 跨范式新分支 Branch A->E（含 99% IoU 交付闭环）
# 数据口径：BONAI 1024 75.29% 同口径训练与审核，冠军补跑 WHU/Inria 零样本
# 严禁占用 GPU 0 或启用双卡！
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

BASE="${BASE:-/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205}"
CACHE="${CACHE:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1}"
BONAI_ROOT="${BONAI_ROOT:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/屋顶纠错迁移包_20261028_多轮训练版/architecture/datasets/BONAI}"
MANIFEST="${MANIFEST:-/home/sxzx409/roof_datasets_20261202/prepared_whu_inria_eval/whu_inria_eval_manifest.json}"
PY="${PY:-/run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/env/bin/python}"
ACC_PY="${ACC_PY:-/home/sxzx409/miniconda3/envs/cug_overlock/bin/python}"
ACC_BASE="${ACC_BASE:-/home/sxzx409/roof_correction/accuracy/roof_overlock_dino_mid76_20261203}"
PRETRAINED="${PRETRAINED:-/home/sxzx409/roof_backbone2025_20261202/weights/vssm1_tiny_0230s_ckpt_epoch_264.pth}"
V0_CKPT="${V0_CKPT:-/home/sxzx409/roof_backbone2025_20261202/runs/b2_vmamba_t_w2e2/best.pt}"
V0_REP="${V0_REP:-/home/sxzx409/roof_backbone2025_20261202/runs/b2_vmamba_t_w2e2/final_report.json}"
OLD_V3_CKPT="${OLD_V3_CKPT:-/home/sxzx409/roof_correction/lightweight/roof_light_iou76_v1v6_20261203/runs/v3_dual_shift/best.pt}"
SAM_REPO="${SAM_REPO:-/home/sxzx409/roof_sota_bench_20261202/repos/SAMRefiner}"
SAM_CKPT="${SAM_CKPT:-/home/sxzx409/roof_sota_bench_20261202/weights/sam_vit_b_01ec64.pth}"

export VMAMBA_VENDOR_DIR="${VMAMBA_VENDOR_DIR:-/home/sxzx409/roof_backbone2025_20261202/vendor/vmamba_src/models}"
export CC="${CC:-/home/sxzx409/miniconda3/envs/cug_overlock/bin/x86_64-conda-linux-gnu-gcc}"
export PYTHONPATH="$BASE/code:${PYTHONPATH:-}"

mkdir -p "$BASE/logs" "$BASE/runs" "$BASE/resolved_configs" "$BASE/phys3d_cache" "$BASE/teacher_cache"

summarize_queue() {
  "$PY" - "$BASE" <<'PYEOF'
import json, sys
from pathlib import Path

base = Path(sys.argv[1])
order = [
    'v0_vmamba_heavy_76_ref',
    'r0_v3_recalib_c98',
    'r1_v3_fast_base',
    'r2_plus_o3',
    'r3_plus_shiftwarp',
    'r4_plus_o1v2',
    'r5_plus_o2fg',
    'r6_plus_o4_dysample',
    'best_champion_3ds_eval',
    'branch_a_inst_poly',
    'branch_b_prompt_sam',
    'branch_c_bridge_flow',
    'branch_d_phys3d_distill',
    'branch_e_triage_zoom_99',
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
        'vram_mib': lat.get('round2_peak_vram_mib'),
        'bonai_init': pct(b.get('initial_corrupted_macro_iou')),
        'bonai_nogate': pct(bn.get('final_corrupted_macro_iou')),
        'bonai_gated': pct(b.get('final_corrupted_macro_iou')),
        'bonai_tta': pct(bt.get('final_corrupted_macro_iou')),
        'bonai_clean': pct(b.get('clean_iou')),
        'bonai_rgb': pct(b.get('rgb_only_iou')),
        'bonai_shift': pct((bm.get('shift') or {}).get('final_iou')),
        'bonai_partial': pct((bm.get('partial') or {}).get('final_iou')),
        'bonai_missing': pct((bm.get('missing') or {}).get('final_iou')),
        'bonai_mixed': pct((bm.get('mixed') or {}).get('final_iou')),
        'whu_gated': pct(w.get('final_corrupted_macro_iou')),
        'inria_gated': pct(i.get('final_corrupted_macro_iou')),
        '3ds_gated': pct(s3.get('mild85_gated_macro_iou')),
        'review_pct_for_90_95_98_99': orc if orc else None,
    })
(base / 'queue_summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(f'=== UPDATED R0-R6 + BRANCH A-E SUMMARY ({len(rows)} completed) ===', flush=True)
PYEOF
}

resolve_best_config() {
  local TARGET_RUN="$1"
  local CANDIDATES="$2"
  local PATCH_JSON="$3"
  "$PY" - "$BASE" "$TARGET_RUN" "$CANDIDATES" "$PATCH_JSON" <<'PYEOF'
import json, sys
from pathlib import Path

base = Path(sys.argv[1])
target_run = sys.argv[2]
candidates = [c for c in sys.argv[3].split(',') if c]
patch = json.loads(sys.argv[4])

best_name, best_score = None, -1.0
fallback_name, fallback_score = None, -1.0

for cname in candidates:
    fp = base / 'runs' / cname / 'final_report.json'
    cfg_p = base / 'runs' / cname / 'config_used.json'
    if not fp.exists() or not cfg_p.exists():
        continue
    d = json.loads(fp.read_text(encoding='utf-8'))
    g = d.get('audit_1024_mild85_gated') or {}
    iou = float(g.get('final_corrupted_macro_iou') or 0.0)
    cln = float(g.get('clean_iou') or 0.0)
    if iou > fallback_score:
        fallback_score, fallback_name = iou, cname
    if cln >= 0.978 and iou > best_score:
        best_score, best_name = iou, cname

chosen = best_name or fallback_name
if not chosen:
    raise RuntimeError(f'No finished candidate found among {candidates}')

cfg = json.loads((base / 'runs' / chosen / 'config_used.json').read_text(encoding='utf-8'))
for k, v in patch.items():
    if isinstance(v, dict) and isinstance(cfg.get(k), dict):
        cfg[k].update(v)
    else:
        cfg[k] = v
cfg['parent_base'] = chosen

out_p = base / 'resolved_configs' / f'{target_run}.json'
out_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(f'>>> [AUTO-SELECT BASE] {target_run} inherited from {chosen} (gated={max(best_score, fallback_score)*100:.2f}%)', flush=True)
PYEOF
}

run_train_step() {
  local RUN_NAME="$1"
  local CFG_PATH="$2"
  if [ -f "$BASE/runs/$RUN_NAME/final_report.json" ]; then
    echo ">>> [SKIP DONE] $RUN_NAME"
    return 0
  fi
  echo ">>> [TRAIN GPU1 C98] $RUN_NAME started at $(date)"
  "$PY" "$BASE/code/light_correction/train_lite.py" \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$CFG_PATH" \
    --pretrained-file "$PRETRAINED" \
    --input-mode mild85 \
    --run-name "$RUN_NAME" \
    > "$BASE/logs/${RUN_NAME}.log" 2>&1
  "$PY" - "$BASE/runs/$RUN_NAME/final_report.json" "$CFG_PATH" <<'PYEOF'
import json, sys
from pathlib import Path
rp, cp = Path(sys.argv[1]), Path(sys.argv[2])
if rp.exists() and cp.exists():
    d = json.loads(rp.read_text(encoding='utf-8'))
    c = json.loads(cp.read_text(encoding='utf-8'))
    if 'parent_base' in c:
        d['parent_base'] = c['parent_base']
        rp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
PYEOF
  echo ">>> [DONE GPU1 C98] $RUN_NAME finished at $(date)"
  summarize_queue
}

echo "=== [GPU1 MASTER QUEUE: R0-R6 -> BRANCH A-E START] $(date) ==="

# ---------------- PART 1: R0 -> R6 ----------------

if [ ! -f "$BASE/runs/r0_v3_recalib_c98/final_report.json" ] && [ -f "$OLD_V3_CKPT" ]; then
  echo ">>> [Step 0a] Eval-only existing V3 under clean>=98.3% extended grid..."
  "$PY" "$BASE/code/light_correction/train_lite.py" \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/r1_v3_fast_base.json" \
    --checkpoint "$OLD_V3_CKPT" \
    --run-name r0_v3_recalib_c98 \
    --input-mode mild85 \
    --clean-min-calib 0.983 \
    --eval-only \
    > "$BASE/logs/r0_v3_recalib_c98.log" 2>&1
  summarize_queue
fi

if [ ! -f "$BASE/runs/v0_vmamba_heavy_76_ref/final_report.json" ]; then
  echo ">>> [Step 0b] Eval Legacy V0 on BONAI 75.29% + latency (workers=0 deadlock-free)..."
  "$PY" "$BASE/code/light_correction/train_lite.py" \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/v1_lite_neck.json" \
    --checkpoint "$V0_CKPT" \
    --legacy-report "$V0_REP" \
    --run-name v0_vmamba_heavy_76_ref \
    --input-mode mild85 \
    --eval-legacy-v0 \
    > "$BASE/logs/v0_vmamba_heavy_76_ref.log" 2>&1
  summarize_queue
fi

run_train_step "r1_v3_fast_base" "$BASE/code/light_correction/configs/r1_v3_fast_base.json"
run_train_step "r2_plus_o3" "$BASE/code/light_correction/configs/r2_plus_o3.json"

resolve_best_config "r3_plus_shiftwarp" "r1_v3_fast_base,r2_plus_o3" '{"model":{"use_shift_warp":true}}'
run_train_step "r3_plus_shiftwarp" "$BASE/resolved_configs/r3_plus_shiftwarp.json"

resolve_best_config "r4_plus_o1v2" "r1_v3_fast_base,r2_plus_o3,r3_plus_shiftwarp" '{"model":{"use_o1_birth":true,"o1_version":"v2"},"loss_weights":{"birth_safe_v2":true}}'
run_train_step "r4_plus_o1v2" "$BASE/resolved_configs/r4_plus_o1v2.json"

resolve_best_config "r5_plus_o2fg" "r1_v3_fast_base,r2_plus_o3,r3_plus_shiftwarp,r4_plus_o1v2" '{"model":{"use_o2_center_fg":true}}'
run_train_step "r5_plus_o2fg" "$BASE/resolved_configs/r5_plus_o2fg.json"

resolve_best_config "r6_plus_o4_dysample" "r1_v3_fast_base,r2_plus_o3,r3_plus_shiftwarp,r4_plus_o1v2,r5_plus_o2fg" '{"use_round2_diff_rule":true,"loss_weights":{"o4_balanced_accept":true},"model":{"use_dysample_s1":true,"use_o4_geo_accept":true}}'
run_train_step "r6_plus_o4_dysample" "$BASE/resolved_configs/r6_plus_o4_dysample.json"

# R 阶段冠军提取（供 3 数据集补测 & Branch E 集成）
R_CHAMP=$("$PY" - "$BASE" <<'PYEOF'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
best_n, best_v = None, -1.0
for n in ['r1_v3_fast_base', 'r2_plus_o3', 'r3_plus_shiftwarp', 'r4_plus_o1v2', 'r5_plus_o2fg', 'r6_plus_o4_dysample']:
    fp = base / 'runs' / n / 'final_report.json'
    if not fp.exists(): continue
    d = json.loads(fp.read_text(encoding='utf-8'))
    g = d.get('audit_1024_mild85_gated') or {}
    iou = float(g.get('final_corrupted_macro_iou') or 0.0)
    cln = float(g.get('clean_iou') or 0.0)
    if cln >= 0.978 and iou > best_v:
        best_v, best_n = iou, n
print(best_n or 'r1_v3_fast_base')
PYEOF
)

if [ ! -f "$BASE/runs/best_champion_3ds_eval/final_report.json" ] && [ -f "$MANIFEST" ]; then
  echo ">>> [R Champion 3-DS Eval] $R_CHAMP..."
  "$PY" "$BASE/code/light_correction/train_lite.py" \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/runs/$R_CHAMP/config_used.json" \
    --checkpoint "$BASE/runs/$R_CHAMP/best.pt" \
    --multi-data-manifest "$MANIFEST" \
    --run-name best_champion_3ds_eval \
    --input-mode mild85 \
    --eval-only \
    > "$BASE/logs/best_champion_3ds_eval.log" 2>&1
  summarize_queue
fi

# ---------------- PART 2: 跨范式新分支 Branch A -> B -> C -> D -> E ----------------

# Branch A: 实例级显式刚体配准 + 建筑直边正交方向场
if [ ! -f "$BASE/runs/branch_a_inst_poly/final_report.json" ]; then
  echo ">>> [Branch A] Instance Rigid Reg + FrameField started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch a \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_a_inst_poly.json" \
    --pretrained-file "$PRETRAINED" \
    --run-name branch_a_inst_poly \
    > "$BASE/logs/branch_a_inst_poly.log" 2>&1
  echo ">>> [DONE Branch A] finished at $(date)"
  summarize_queue
fi

# Branch B: Prompt-Driven 轻量 SAM 双向交叉注意力解码器 + SAM ViT-B 特征蒸馏
if [ ! -f "$BASE/runs/branch_b_prompt_sam/final_report.json" ]; then
  echo ">>> [Branch B] Prompt-SAM TwoWay Decoder + SAM ViT-B Distill started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch b \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_b_prompt_sam.json" \
    --pretrained-file "$PRETRAINED" \
    --sam-repo "$SAM_REPO" \
    --sam-checkpoint "$SAM_CKPT" \
    --run-name branch_b_prompt_sam \
    > "$BASE/logs/branch_b_prompt_sam.log" 2>&1
  echo ">>> [DONE Branch B] finished at $(date)"
  summarize_queue
fi

# Branch C: 坏掩码 -> 真屋顶 条件桥接流匹配 (Rectified Bridge Flow)
if [ ! -f "$BASE/runs/branch_c_bridge_flow/final_report.json" ]; then
  echo ">>> [Branch C] Rectified Bridge Flow (4-step ODE) started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch c \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_c_bridge_flow.json" \
    --pretrained-file "$PRETRAINED" \
    --run-name branch_c_bridge_flow \
    > "$BASE/logs/branch_c_bridge_flow.log" 2>&1
  echo ">>> [DONE Branch C] finished at $(date)"
  summarize_queue
fi

# Branch D 前置准备: 15秒提取 BONAI 3D 偏移矢量 + 60秒只读导出精度线软标签
if [ ! -f "$BASE/phys3d_cache/phys3d_index.json" ] && [ -d "$BONAI_ROOT" ]; then
  echo ">>> [Prep Branch D] Building BONAI 3D offset & facade cache..."
  "$PY" "$BASE/code/light_correction/build_phys3d_cache.py" \
    --bonai-root "$BONAI_ROOT" \
    --out-dir "$BASE/phys3d_cache" \
    > "$BASE/logs/prep_phys3d_cache.log" 2>&1 || true
fi

if [ ! -f "$BASE/teacher_cache/teacher_index.json" ] && [ -x "$ACC_PY" ] && [ -f "$ACC_BASE/runs/e1_overlock_dino/best.pt" ]; then
  echo ">>> [Prep Branch D] Exporting OverLoCK+DINOv3 soft teacher probs (GPU 1)..."
  "$ACC_PY" "$BASE/code/light_correction/export_teacher_probs.py" \
    --acc-code-dir "$ACC_BASE/code" \
    --checkpoint "$ACC_BASE/runs/e1_overlock_dino/best.pt" \
    --config "$ACC_BASE/runs/e1_overlock_dino/config_used.json" \
    --cache "$CACHE" \
    --bonai-root "$BONAI_ROOT" \
    --out-dir "$BASE/teacher_cache" \
    > "$BASE/logs/prep_teacher_cache.log" 2>&1 || true
fi

# Branch D: BONAI 3D 偏移矢量物理监督 + 精度线跨线知识蒸馏 (0 推理开销)
if [ ! -f "$BASE/runs/branch_d_phys3d_distill/final_report.json" ]; then
  echo ">>> [Branch D] 3D Offset Physics + Cross-Line Distillation started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch d \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_d_phys3d_distill.json" \
    --pretrained-file "$PRETRAINED" \
    --phys3d-dir "$BASE/phys3d_cache" \
    --teacher-dir "$BASE/teacher_cache" \
    --run-name branch_d_phys3d_distill \
    > "$BASE/logs/branch_d_phys3d_distill.log" 2>&1
  echo ">>> [DONE Branch D] finished at $(date)"
  summarize_queue
fi

# Branch E: 专职 SparseROI2xRefiner + 正交多分支集成 + 99% IoU 交付闭环曲线
if [ ! -f "$BASE/runs/branch_e_triage_zoom_99/final_report.json" ]; then
  ENS_RUNS="$BASE/runs/$R_CHAMP,$BASE/runs/branch_a_inst_poly,$BASE/runs/branch_b_prompt_sam,$BASE/runs/branch_c_bridge_flow,$BASE/runs/branch_d_phys3d_distill"
  echo ">>> [Branch E] SparseROI2xRefiner + Orthogonal Ensemble + 99% Curve started at $(date)"
  "$PY" "$BASE/code/light_correction/train_branches.py" \
    --branch e \
    --work-root "$BASE" \
    --cache "$CACHE" \
    --config "$BASE/code/light_correction/configs/branch_e_triage_zoom_99.json" \
    --ensemble-runs "$ENS_RUNS" \
    --run-name branch_e_triage_zoom_99 \
    > "$BASE/logs/branch_e_triage_zoom_99.log" 2>&1
  echo ">>> [DONE Branch E] finished at $(date)"
  summarize_queue
fi

echo "=== [GPU1 MASTER QUEUE: R0-R6 + BRANCH A-E ALL DONE] $(date) ==="
