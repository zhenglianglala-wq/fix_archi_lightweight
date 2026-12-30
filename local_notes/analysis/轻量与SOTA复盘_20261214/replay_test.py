from pathlib import Path
import json,sys,hashlib,subprocess,time
D=Path(__file__).resolve().parent
R=D/'replay'
L=D/'raw/roof_correction/lightweight'
ROOT=D.parents[2]
sys.path[:0]=[str(next(L.glob('bench*/code'))),str(next(L.glob('roof_light_iou76_r*/code/light_correction')))]
import torch
from benchmark_3ds_baselines_sota import CRMCorrector
from mild_corrupt import DualTierRoofEpisodes
torch.set_num_threads(4)
torch.set_grad_enabled(False)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
g=json.loads((R/'partition.json').read_text())
def ds(s):
 return DualTierRoofEpisodes(R,ROOT,'validation',dict(validation_crops_per_image=1,patch_size=1024,validation_seed=20261202+777),None,training=False,severity='mild85',excluded_groups=['L18_107040_219552'],allowed_groups=set(g[s+'_groups']))
cal,aud=ds('calibration'),ds('audit')
assert len(aud)==len(cal)==1440
q4=json.load(open(next(L.glob('light*/runs/q4*/visual*/cases.json'))))['cases']
indices=[1027,1134,1305]
todo=[('audit',aud,i) for i in indices]
import random
rng=random.Random(20261214)
for group in sorted(g['calibration_groups']):
 choices=[i for i in range(0,len(cal),5) if cal.records[cal.indices[i]//5]['group']==group]
 if choices:
  start=rng.choice(choices)
  todo.extend(('calibration',cal,start+k) for k in range(5))
records=[ds.records[ds.indices[i]//5] for _,ds,i in todo]
if '--fetch' in sys.argv:
 import re
 paths=sorted(set(rec['cache_file'] for rec in records))
 assert all(re.fullmatch(r'validation/[a-z0-9A-Z_.-]+\.npz',p) for p in paths)
 with (R/'subset.tar.gz').open('wb') as fo:
  subprocess.run(['ssh','sxzx','cd /run/media/sxzx409/c35499f3-7119-4995-a32d-8e552317e8ee/sxzx/zl/fix_architecture/convery/architecture_correction/prepared/native_full_v1 && tar czf - '+' '.join(paths)],stdout=fo,check=True)
 subprocess.run(['tar','xzf',str(R/'subset.tar.gz'),'-C',str(R)],check=True)
for rec in records:
 assert digest(R/rec['cache_file'])==rec['cache_sha256'] and digest(ROOT/'datasets/BONAI'/rec['image'])==rec['image_sha256']
model=CRMCorrector().eval()
ck=torch.load(R/'crm.pt',map_location='cpu',weights_only=True)
assert ck['epoch']==57
model.load_state_dict(ck['model'],strict=True)
print('verified',len(todo),digest(R/'crm.pt'),flush=True)
def num(mask):return int(mask.sum())
def evaluate(p):
 p=p.bool()
 tp=num(p & ref & v); union=num((p|ref)&v)
 return dict(tp=tp,union=union,iou=tp/max(1,union),repair=num((p==ref)&(prior!=ref)&v),damage=num((p!=ref)&(prior==ref)&v),fp=num(p&~ref&v),fn=num(~p&ref&v))
def without_offset(m,args,out):return torch.zeros_like(out)
def no_prior(m,args):
 x=args[0].clone();x[:,-1]=0;return (x,)
with (R/'replay.jsonl').open('w') as f:
 for split,dataset,i in todo:
  t=time.time(); batch=dataset[i]
  rgb=batch['rgb'][None];prior=batch['initial'][None];ref=batch['reference'][None].bool();v=batch['valid'][None].bool()
  assert rgb.shape==(1,3,1024,1024)
  row=dict(split=split,i=i,source=json.loads(batch['source']),original=evaluate(prior))
  if split=='audit':
   case=next(c for c in q4 if c['idx']==i)
   assert abs(row['original']['iou']-case['init_iou'])<1e-6 and row['source']==json.loads(case['source'])
  for condition in (['base'] if split=='audit' else ['base','offset_zero','early_prior_zero','late_prior_zero']):
   handle=None
   if condition=='offset_zero':handle=model.offset_head.register_forward_hook(without_offset)
   if condition=='early_prior_zero':handle=model.stem.register_forward_pre_hook(no_prior)
   if condition=='late_prior_zero':handle=model.implicit_mlp.register_forward_pre_hook(no_prior)
   prob=model.predict_prob(rgb,prior)
   if handle:handle.remove()
   pred=prob>=torch.where(prior.bool(),0.5,0.60)
   row[condition]=evaluate(pred)
   if split=='audit':
    import numpy as np
    np.savez_compressed(R/('crm_'+str(i)+'.npz'),pred=pred.numpy().squeeze(),valid=v.numpy().squeeze(),prior=prior.bool().numpy().squeeze(),ref=ref.numpy().squeeze())
  print(json.dumps(row),file=f,flush=True)
  print(i,round(row['base']['iou'],4),round(time.time()-t,2),flush=True)
