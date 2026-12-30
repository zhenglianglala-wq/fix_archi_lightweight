"""Inference-only intervention: fixed original Z boxes, switch the local mask input."""
from diagnose import *

torch.set_num_threads(4);device='mps' if torch.backends.mps.is_available() else 'cpu'
cfg=json.loads((ROOT/'tasks/correction/unet_baseline/configs/staged_v1.json').read_text());data,_=load(cfg);val=data['validation'];cases=validation_cases(val,cfg['seed']);run=ROOT/cfg['output_root']
model,_=load_model(run/'control/best.pt',device);events=json.loads((run/'zoom/observation_trace.json').read_text());by_case={i:[] for i in range(len(cases))}
for e in events:by_case[e['case_index']].append(e)
h=np.stack([val['instances'][c['index']]>0 for c in cases]);v=np.stack([val['valid'][c['index']] for c in cases]);b=np.load(run/'control/validation_predictions.npz')['masks'];results={};saved={}
for policy in ['global_hard','global_soft']:
    masks=[]
    for first in range(0,len(cases),4):
        chunk=cases[first:first+4];rgb=torch.from_numpy(np.stack([val['rgb'][c['index']] for c in chunk]).transpose(0,3,1,2).copy()).to(device,dtype=torch.float32)/255
        prior=torch.from_numpy(np.stack([c['prior'] for c in chunk])[:,None].copy()).to(device,dtype=torch.float32)
        with torch.inference_mode():
            logits=model(rgb,prior)
            for rnd in range(2):
                boxes=[{**e,'batch':k} for k in range(len(chunk)) for e in by_case[first+k] if e['round']==rnd]
                if not boxes:continue
                updated=(logits>=0).float() if policy=='global_hard' else logits.sigmoid()
                local=model(crop_batch(rgb,boxes,128),crop_batch(updated,boxes,128,'nearest' if policy=='global_hard' else 'bilinear'))
                logits,_=paste_residual(logits,local-crop_batch(logits,boxes,128),boxes)
            masks.extend(logits.sigmoid().cpu().numpy()[:,0]>=.5)
    p=np.asarray(masks);saved[policy]=p;results[policy]={}
    for mode in ['clean','shift','partial','missing','mixed','dirty']:
        ids=[j for j,c in enumerate(cases) if (c['mode']!='clean' if mode=='dirty' else c['mode']==mode)]
        valid=v[ids];t=h[ids];q=p[ids];base=b[ids]
        results[policy][mode]={**counts(q,t,valid),'fixed':int(((base!=t)&(q==t)&valid).sum()),'damaged':int(((base==t)&(q!=t)&valid).sum())}
    print(policy,json.dumps(results[policy]['dirty']),flush=True)
np.savez_compressed(OUT/'prior_intervention_predictions.npz',**saved)
write('prior_intervention.json',{'device':device,'protocol':'Frozen B; original selected Z ROIs and 128 input fixed. Local input changed from original prior to current corrected global hard/soft mask; RGB/paste/scales unchanged. No H in inference. Inference distribution changes, no claim of trained module improvement.', 'results':results})
