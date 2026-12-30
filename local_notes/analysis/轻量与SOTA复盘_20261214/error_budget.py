from pathlib import Path
import json,csv
D=Path(__file__).resolve().parent
bands=json.load(open(D/'band_ceiling.json'))
modes=['shift','partial','missing','mixed']
out=[]
for a in csv.DictReader(open(D/'metrics.csv',encoding='utf-8-sig')):
 if a['input']!='75.2916' or not a['key'].startswith('audit_1024'):continue
 for mode in modes:
  g=bands[mode]; n=g['tp']+g['fn']; err=g['fp']+g['fn']; fixed=int(a[mode+'_repaired_pixels']);damaged=int(a[mode+'_damaged_pixels']);rem=err+damaged-fixed
  iou=float(a[mode])/100
  tp=iou*rem/(1-iou); fn=n-tp; fp=rem-fn
  assert abs(float(a[mode+'_initial_iou'])-g['band']['0'])<1e-6
  out.append(dict(model=a['model'],key=a['key'],mode=mode,ref_pixels=n,initial_error=err,fixed=fixed,damaged=damaged,final_error=rem,final_FP_est=round(fp),final_FN_est=round(fn),max_rounding_px=round(0.0000005*rem/(1-iou-0.0000005)**2)+1,net_reduction_ratio=round((fixed-damaged)/err,5),repair_recall=round(fixed/err,5)))
with (D/'errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
for prefix in ['sota_crm','p6_','v3_','q1_','q4_','bgpeel_v4','physaero','breakout','r6_ch']:
 rows=[a for a in out if a['model'].startswith(prefix) and a['key'].endswith(('_gated','_calibrated'))]
 sums=[sum(a[k] for a in rows) for k in ['initial_error','fixed','damaged','final_error','final_FP_est','final_FN_est']]
 print(prefix,[round(t/1e6,3) for t in sums],round(100*sums[1]/sums[0],2),round(100*(1-sums[3]/sums[0]),2),[(round(a['final_FP_est']/1e6,2),round(a['final_FN_est']/1e6,2)) for a in rows])
