"""精度线候选上限诊断：用正式报告的修好/改坏像素与重建的输入计数，估计
(1) 若接受头完美（保留全部修好、拒绝全部改坏）可达交并比 —— 候选覆盖上限；
(2) 达到每类交并比 90% 需要的净消除比例。
只读报告，无新推理。修好像素在 FP/FN 间的分配按初始比例近似。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "remote_evidence/accuracy/roof_overlock_dino_mid76_20261203/runs"
REPLAY = HERE.parent / "双线深审_20261204/增量复核/输入重放与错误恢复.json"
init = json.loads(REPLAY.read_text())["accuracy"]["initial_counts"]
MODES = ["shift", "partial", "missing", "mixed"]


def iou_after(c, repaired, damaged):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    err = fp + fn
    r_fp = repaired * fp / err
    r_fn = repaired * fn / err
    # 改坏按 1:1 分到新 FP 与新 FN（近似）
    tp2 = tp + r_fn - damaged / 2
    fp2 = fp - r_fp + damaged / 2
    fn2 = fn - r_fn + damaged / 2
    return tp2 / (tp2 + fp2 + fn2)


def need_net_for(c, target=0.90):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    err = fp + fn
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if iou_after(c, mid * err, 0) >= target:
            hi = mid
        else:
            lo = mid
    return hi


out = {"need_net_fraction_for_iou90": {m: round(need_net_for(init[m]), 4) for m in MODES}, "runs": {}}
print("每类达到交并比90%所需净消除比例:", out["need_net_fraction_for_iou90"])
print()
print(f"{'模型':16s}{'评估':10s} | " + " | ".join(f"{m:^27s}" for m in MODES) + " | 宏平均 实际/完美接受")
for run in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.name.startswith("._")):
    rep = json.loads((run / "final_report.json").read_text())
    out["runs"][run.name] = {}
    for key, tag in [("audit_1024_mild85_gated", "门控"), ("audit_1024_mild85_nogate", "无门控"),
                     ("audit_1024_mild85_r1_nogate_tta4", "TTA4")]:
        s = rep.get(key)
        if not s:
            continue
        cells, actual, oracle = [], [], []
        rec = {}
        for m in MODES:
            c = init[m]
            err = c["fp"] + c["fn"]
            bm = s["by_mode"][m]
            rep_frac = bm["repaired_pixels"] / err
            dmg_frac = bm["damaged_pixels"] / err
            o = iou_after(c, bm["repaired_pixels"], 0)
            actual.append(bm["final_iou"]); oracle.append(o)
            rec[m] = {"repaired_frac": round(rep_frac, 4), "damaged_frac": round(dmg_frac, 4),
                      "final_iou": bm["final_iou"], "perfect_accept_iou": round(o, 4)}
            cells.append(f"修{rep_frac*100:5.1f} 坏{dmg_frac*100:5.1f} 完美{o*100:5.1f}")
        out["runs"][run.name][tag] = rec
        print(f"{run.name:16s}{tag:10s} | " + " | ".join(cells)
              + f" | {sum(actual)/4*100:5.2f}/{sum(oracle)/4*100:5.2f}")

(HERE / "candidate_ceiling.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
