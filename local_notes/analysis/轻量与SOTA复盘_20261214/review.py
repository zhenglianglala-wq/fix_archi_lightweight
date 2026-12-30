from pathlib import Path
import json,csv,hashlib,statistics
from collections import Counter
root=Path(__file__).resolve().parent
raw=root/'raw'
def read(p):return json.loads(p.read_text())
def write(name,rows):
 with (root/name).open('w',encoding='utf-8-sig',newline='') as fo:
  wr=csv.DictWriter(fo,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
  wr.writeheader();wr.writerows(rows)
def pct(x):return None if x==None else round(100*x,4)
modes=['shift','partial','missing','mixed']
results=[]; inventory=[]; cases=[]; timelines=[]
for p in sorted(raw.rglob('runs/*')):
 if not p.is_dir() or p.name.startswith(('._','smoke')): continue
 n=p.name; folder=p.parents[1].name; f=p/'final_report.json'; h=p/'history.jsonl'
 hist=[json.loads(l) for l in h.read_text().splitlines() if l.strip()] if h.exists() else []
 d=read(f) if f.exists() else {}
 for x in hist: timelines.append(dict(folder=folder,model=n,**x))
 for c in p.glob('visual*/cases.json'):
  for case in read(c)['cases']:
   cases.append(dict(model=n,**case))
 inventory.append(dict(folder=folder,model=n,report=f.exists(),rows=len(hist),stages=dict(Counter(t.get('stage','train') for t in hist)),best_reported=d.get('best_epoch'),hours_history=round(sum(t.get('seconds',t.get('elapsed_sec',0)) for t in hist)/3600,3) if hist else None,params=d.get('total_parameters'),sha256=hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None))
 for k,a in list(d.items())+([('audit_1024',d)] if 'by_mode' in d else []):
  if not k.startswith(('audit_','calibrate_')) or not isinstance(a,dict) or 'by_mode' not in a:continue
  b=a['by_mode']; r=sum(b[m]['repaired_pixels'] for m in modes); bad=sum(b[m]['damaged_pixels'] for m in modes)
  assert abs(statistics.mean(b[m]['final_iou'] for m in modes)-a['final_corrupted_macro_iou'])<1.1e-6,(n,k)
  assert r-bad==a['corrupted_net_errors_removed'],(n,k)
  row=dict(folder=folder,model=n,key=k,params=d.get('total_parameters'),input=pct(a.get('initial_corrupted_macro_iou')),final=pct(a['final_corrupted_macro_iou']),clean=pct(a['clean_iou']),round1=pct(a.get('round1_corrupted_macro_iou')),bf1=pct(a.get('final_corrupted_boundary_f1_2px')),edit_precision=pct(a['corrupted_edit_precision']),repaired=r,damaged=bad,net=r-bad,clean_damage=b['clean']['damaged_pixels'],**{m:pct(b[m]['final_iou']) for m in modes})
  for m in modes:
   for metric in ['initial_iou','repaired_pixels','damaged_pixels','net_errors_removed','boundary_f1_2px','edit_precision']:row[m+'_'+metric]=b[m].get(metric)
  results.append(row)
  if k.startswith('audit_1024') and ('gated' in k or 'calibrated' in k and 'initial' not in k or k=='audit_1024'):
   z=d.get(k.replace('gated','nogate').replace('calibrated','direct'),a); e=[d.get(k.replace('1024',x),{}) for x in ['whu_512','inria_1024']]
   print(n[:16],*[round(row[j],2) if row[j]!=None else '-' for j in ['input','final','clean',*modes,'bf1','edit_precision']],*[round(row[j]/1e6,2) for j in ['repaired','damaged','net','clean_damage']], 'raw',*[round(z[j]*100,2) for j in ['final_corrupted_macro_iou','clean_iou']], 'ext',*[round(w.get('final_corrupted_macro_iou',0)*100,2) for w in e])
write('metrics.csv',results);write('runs.csv',inventory);write('epochs.csv',timelines);write('cases.csv',cases)
print(len(inventory),len(results),len(timelines),len(cases))
