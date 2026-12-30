"""汇总两线 76 档全部正式 final_report（只读工作站报告副本，不重算预测）。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "remote_evidence"
RUNS = sorted(p for p in ROOT.rglob("final_report.json") if not p.name.startswith("._"))
MODES = ["shift", "partial", "missing", "mixed"]

rows = []
for p in RUNS:
    d = json.loads(p.read_text())
    name = d["run_name"]
    line = "light" if "lightweight" in str(p) else "acc"
    row = {"line": line, "run": name, "params_M": round(d.get("total_parameters", 0) / 1e6, 2),
           "clean_met_calib": d.get("clean_threshold_met_on_calib"), "rule": d.get("selected_rule")}
    lat = d.get("latency_1024_bf16") or {}
    row["lat_r1"] = lat.get("round1_median_ms"); row["lat_r2"] = lat.get("round2_median_ms")
    for key in ["calibrate_1024_mild85_gated", "audit_1024_mild85_nogate", "audit_1024_mild85_gated",
                "audit_1024_mild85_r1_nogate_tta4"]:
        s = d.get(key)
        if not s:
            continue
        tag = key.replace("_1024_mild85", "")
        row[tag] = {
            "init": s["initial_corrupted_macro_iou"], "r1": s["round1_corrupted_macro_iou"],
            "final": s["final_corrupted_macro_iou"], "clean": s["clean_iou"], "rgb": s["rgb_only_iou"],
            "bf1": s["final_corrupted_boundary_f1_2px"], "rep": s["corrupted_repaired_pixels"],
            "dmg": s["corrupted_damaged_pixels"], "prec": s["corrupted_edit_precision"],
            "clean_r1": s["by_mode"]["clean"]["round1_iou"],
            "clean_dmg": s["by_mode"]["clean"]["damaged_pixels"],
            "modes": {m: s["by_mode"][m]["final_iou"] for m in MODES},
            "modes_init": {m: s["by_mode"][m]["initial_iou"] for m in MODES},
        }
    rows.append(row)

out = Path(__file__).resolve().parent / "runs_summary.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

def pct(x):
    return "  NA  " if x is None else f"{100*x:6.2f}"

print("线  模型                    参数M  r1ms   | 审核门控: 输入  首轮  两轮  保持  纯影像 2pxF1 修改精确 | 偏移 缺损 漏标 混合 | 审核无门控:两轮 保持 | 校准门控:两轮 保持 达线")
for r in rows:
    a = r.get("audit_gated", {}); n = r.get("audit_nogate", {}); c = r.get("calibrate_gated", {})
    m = a.get("modes", {})
    print(f"{r['line']:5s} {r['run']:24s} {r['params_M']:6.2f} {r['lat_r1'] or 0:6.1f} | "
          f"{pct(a.get('init'))}{pct(a.get('r1'))}{pct(a.get('final'))}{pct(a.get('clean'))}{pct(a.get('rgb'))}{pct(a.get('bf1'))}{pct(a.get('prec'))} | "
          + "".join(pct(m.get(k)) for k in MODES)
          + f" | {pct(n.get('final'))}{pct(n.get('clean'))} | {pct(c.get('final'))}{pct(c.get('clean'))} {r['clean_met_calib']}")
