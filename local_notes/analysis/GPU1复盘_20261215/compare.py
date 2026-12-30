"""Rebuild audit tables from read-only snapshots. Validation and audit never mixed."""
from pathlib import Path
import csv,json,statistics as st,hashlib
root=Path(__file__).resolve().parent
old=root.parent/'轻量与SOTA复盘_20261214'
bench=root/'sota/bench_baselines_sota_3ds_20261209/runs'
live=root/'live/early_cascade_x_20261214/runs'
modes=('shift','partial','missing','mixed')
sets={'BONAI':'1024','WHU':'whu_512','Inria':'inria_1024'}
def dump(name,rows):
 with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
  w.writeheader(); w.writerows(rows)
def load(f):return json.loads(f.read_text())
def single(pat,folder):
 matches=[p for p in folder.glob(pat) if not p.name.startswith('.')]
 assert len(matches)==1, matches
 return matches[0]
def hist(path):return [json.loads(s) for s in (path/'history.jsonl').read_text().splitlines() if s.strip()]
names={'VMamba':'raw_vmamba','OverLoCK':'raw_overlock','CRM':'sota_crm','CascadePSP':'sota_cascadepsp','SegRefiner':'sota_segrefiner','X1':'x1_'}
paths={k:single(n+'*',live if k=='X1' else bench) for k,n in names.items()}
for k,n in {'V3':'v3_dual_shift','R6':'r6_champion_3ds_train','P6':'p6_obj_gate_style_film','Q1':'q1_raft_corr_align','Q3':'q3_incontext_query_inst','HRNet':'breakout_hrnet_polysdf_3ds'}.items():
 paths[k]=single('*/runs/'+n,old/'raw/roof_correction/lightweight')
band=load(old/'band_ceiling.json')
summary=[]; detail=[]; records={}; checks=[]
for name,path in paths.items():
 f=path/'final_report.json'; d=load(f)
 checks.append(dict(name=name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),source=str(f.relative_to(root.parent))))
 if name in names and name!='X1': assert d['summary_3datasets_calibrated'] is None
 for ds,key in sets.items():
  for variant in ['direct','calibrated','nogate','gated']:
   a=d.get('audit_'+key+'_mild85_'+variant)
   if not a: continue
   b=a['by_mode']
   for field in ('initial','final'):
    assert abs(st.mean(b[m][field+'_iou'] for m in modes)-a[field+'_corrupted_macro_iou'])<1.1e-6
   fixed=sum(b[m]['repaired_pixels'] for m in modes)
   bad=sum(b[m]['damaged_pixels'] for m in modes)
   assert fixed-bad==a['corrupted_net_errors_removed']
   row=dict(model=name,dataset=ds,rule=variant,params=d['total_parameters'],input=a['initial_corrupted_macro_iou'],first=a['round1_corrupted_macro_iou'],final=a['final_corrupted_macro_iou'],clean=a['clean_iou'],bf1=a['final_corrupted_boundary_f1_2px'],precision=a['corrupted_edit_precision'],repaired=fixed,damaged=bad,net=fixed-bad,clean_damage=b['clean']['damaged_pixels'],**{m:b[m]['final_iou'] for m in modes})
   summary.append(row)
   if variant in ('gated','calibrated'):records[name,ds]=row
   for m in modes:
    t=b[m]
    r=dict(model=name,dataset=ds,rule=variant,mode=m,**t)
    if ds=='BONAI':
     g=band[m]; err=g['fp']+g['fn']; rem=err-t['net_errors_removed']
     assert abs(t['initial_iou']-g['band']['0'])<1.1e-6
     r.update(initial_errors=err,remaining_errors=rem,repair_recall=t['repaired_pixels']/err)
    detail.append(r)
dump('sources.csv',checks);dump('audit.csv',summary);dump('modes.csv',detail)
for k,a in records.items():
 print(*k,*[round(a[f]*100,3) for f in ['final','clean','bf1','precision',*modes]],*[a[f] for f in ['repaired','damaged','net','clean_damage']])
for k in ('X1','R6','P6','Q1','Q3'):
 v=[records[k,j] for j in sets]
 print(k,'macro',st.mean(a['final'] for a in v)*100,'first',st.mean(a['first'] for a in v)*100,'modes',*[round(100*st.mean(a[f] for a in v),3) for f in modes])
for ds in sets:
 for name in (['CascadePSP','CRM','V3','HRNet','R6'] if ds=='BONAI' else ['R6','P6']):
  x=records['X1',ds]; z=records[name,ds]
  print(ds,'X1 minus',name,*[round((x[f]-z[f])*100,4) for f in ['final','clean','bf1',*modes]],*[x[f]-z[f] for f in ['repaired','damaged','net']])
for k in ('X1','CascadePSP','CRM','SegRefiner'):
 print(k,[(r['mode'],r['repaired_pixels'],r['damaged_pixels'],r['remaining_errors'],round(r['repair_recall']*100,2)) for r in detail if r['model']==k and r['dataset']=='BONAI' and r['rule']=='calibrated'])
v=[hist(paths['X1']),hist(single('x3_*',live))]
rows=[]
for i,j in zip(*v):
 assert i['epoch']==j['epoch']
 rows.append(dict(epoch=i['epoch'],x1_iou=i['val1024_cor_iou'],x3_iou=j['val1024_cor_iou'],delta_pp=round(100*(j['val1024_cor_iou']-i['val1024_cor_iou']),4),x1_clean=i['val1024_clean_iou'],x3_clean=j['val1024_clean_iou'],clean_delta_pp=round(100*(j['val1024_clean_iou']-i['val1024_clean_iou']),4),x1_sec=i['seconds'],x3_sec=j['seconds']))
dump('x1_x3_validation.csv',rows)
print('last',rows[-1])
for f in ['x1_iou','x3_iou','delta_pp','x1_clean','x3_clean','clean_delta_pp','x1_sec','x3_sec']:
 print(f,st.mean(r[f] for r in rows[-5:]))
print('cases',len(summary),len(detail))
# Mirror the shuffled schedule in train_x.py, with 603 / 134 / 200 micro-batches.
import random
from collections import Counter
steps=[]
for epoch in range(1,1+len(v[0])):
 order=['bonai']*603+['whu']*134+['inria']*200
 random.Random(20261214+epoch*31).shuffle(order)
 seen=acc=0; groups=[]
 for i,ds in enumerate(order,1):
  if ds=='whu':
   seen+=1
   acc+=12 if seen<134 else 4
  else:acc+=4
  if acc>=16 or i==len(order):
   groups.append(acc); acc=0
 assert sum(groups)==4812
 steps.append(dict(epoch=epoch,updates=len(groups),above16=sum(n>16 for n in groups),samples=sum(groups),**{f'n{k}':t for k,t in Counter(groups).items()}))
dump('x_schedule.csv',steps)
print('updates',min(r['updates'] for r in steps),max(r['updates'] for r in steps),sum(r['updates'] for r in steps),sum(r['above16'] for r in steps))
