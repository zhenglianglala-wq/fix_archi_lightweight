from pathlib import Path
import json,sys,csv
import numpy as np
D=Path(__file__).resolve().parent
r=[json.loads(l) for l in (D/'replay/replay.jsonl').read_text().splitlines() if '"calibration"' in l]
groups=sorted(set(a['source']['group'] for a in r))
modes=['shift','partial','missing','mixed','clean']
inds={(a['source']['group'],a['source']['mode']):a for a in r}
groups=[g for g in groups if all((g,m) in inds for m in modes)]
variants=['original','base','offset_zero','early_prior_zero','late_prior_zero']
v=np.array([[[[inds[g,m][k][f] for f in ['tp','union']] for m in modes] for g in groups] for k in variants],dtype=float)
def calc(z):
 a=z.sum(-3); i=np.divide(a[...,0],a[...,1],where=a[...,1]>0,out=np.ones_like(a[...,0]))
 return np.concatenate([i,i[...,:4].mean(-1,keepdims=True)],axis=-1)*100
values=calc(v)
rng=np.random.default_rng(20261214);draws=rng.integers(0,len(groups),size=(5000,len(groups)))
rep=calc(v[:,draws,:,:]);loo=calc(v[:,np.array([[j for j in range(len(groups)) if j!=i] for i in range(len(groups))]),:,:])
rows=[]
for j,k in enumerate(variants):
 diff=rep[j]-rep[1];leave=loo[j]-loo[1]
 row={'condition':k,'groups':len(groups),**dict(zip(modes+['macro'],values[j].round(4).tolist())), 'delta_macro':round(float(values[j,-1]-values[1,-1]),4),'ci_low':round(float(np.quantile(diff[:,-1],.025)),4),'ci_high':round(float(np.quantile(diff[:,-1],.975)),4),'loo_min':round(float(leave[:,-1].min()),4),'loo_max':round(float(leave[:,-1].max()),4)}
 rows.append(row);print(row)
if '--save' in sys.argv:
 assert len(groups)==24 and len(r)==120
 with (D/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
