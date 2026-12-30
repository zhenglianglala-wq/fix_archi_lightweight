"""Pixel-exact threshold sweep, equal weight per error mode and dataset."""
from collections import Counter
import json
import time

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import maximum_filter

from native import MODES, MODES5, INPUTS
from protocol import boundary_counts, boundary_score

CAL_CLEAN=.986
BLANK=(.5,.6,.7,.8,.88,.94)
EDGE=(.5,.45,.55,.65,.75)
KEEP=(.5,.4,.3,.2)
LEVELS=np.array(sorted(set(BLANK+EDGE+KEEP)),np.float32)
INDEX={float(v):int(np.searchsorted(LEVELS,np.float32(v)))+1 for v in BLANK+EDGE+KEEP}


def regions(prior):
    # 0 far background, 1 near background, 2 original foreground.
    return maximum_filter(prior,size=17,mode='constant').astype(np.int64)+prior


def rule_mask(prior,p,rule):
    return p>=np.array([rule['blank'],rule['edge'],rule['keep']],np.float32)[regions(prior)]


class Sweep:
    def __init__(self):
        self.bins=np.zeros((5,3,2,len(LEVELS)+1),np.int64)

    def push(self,mode,prior,prob,ref,valid):
        if not np.isfinite(prob).all():
            raise FloatingPointError('Non-finite prediction')
        bins=np.searchsorted(LEVELS,prob[valid],side='right')
        n=len(LEVELS)+1
        idx=(regions(prior)[valid]*2+ref[valid])*n+bins
        self.bins[MODES5.index(mode)]+=np.bincount(idx,minlength=6*n).reshape(3,2,n)

    def best(self):
        import itertools
        cum=self.bins[...,::-1].cumsum(-1)[...,::-1]
        positive=cum[:,:,1,0].sum(1)
        best=None
        for a,e,k in itertools.product(BLANK,EDGE,KEEP):
            fp,tp=(cum[:,0,:,INDEX[a]]+cum[:,1,:,INDEX[e]]+cum[:,2,:,INDEX[k]]).T
            scores=tp/np.maximum(1,positive+fp)
            clean,cor=float(scores[-1]),float(scores[:-1].mean())
            passed=clean>=CAL_CLEAN
            key=(passed,cor if passed else clean,clean if passed else cor)
            if best is None or key>best[0]:
                best=key,dict(blank=a,edge=e,keep=k,clean=clean,iou=cor,passed=passed)
        return best[1]


def arrays(batch):
    return [batch[k][0,0].numpy().astype(bool) for k in ('prior','target','valid')]


def predict(model,batch,device):
    x,p = [batch[k].to(device) for k in ('rgb','prior')]
    with torch.autocast('cuda',enabled=device.type=='cuda',dtype=torch.bfloat16):
        first,final,_,_=model.predict_prob(x,p)
        return final[0,0].float().cpu().numpy(),first[0,0].float().cpu().numpy()


@torch.inference_mode()
def calibrate(model,loaders,device):
    model.eval()
    rules={}
    for ds,loader in loaders.items():
        sweep = Sweep()
        for batch in loader:
            prior,ref,valid = arrays(batch)
            sweep.push(batch['mode'][0],prior,predict(model,batch,device)[0],ref,valid)
        rules[ds] = sweep.best()
    macro = float(np.mean([r['iou'] for r in rules.values()]))
    clean = min(r['clean'] for r in rules.values())
    return dict(rules=rules,macro=macro,min_clean=clean,passed=clean>=CAL_CLEAN,
                score=macro-2*max(0,CAL_CLEAN-clean))


def counts(pred,prior,ref,valid,edges=True):
    wrong = (pred!=ref)&valid
    old = (prior!=ref)&valid
    t = Counter(tp=int((pred&ref&valid).sum()),fp=int((pred&~ref&valid).sum()),
                fn=int((~pred&ref&valid).sum()),repaired=int((old&~wrong).sum()),
                damaged=int((~old&wrong).sum()),initial_errors=int(old.sum()))
    if edges:
        t.update(boundary_counts(ref,pred,valid))
        far = ~maximum_filter(prior,size=17,mode='constant')
        t.update(far_errors=int((far&old).sum()),far_repaired=int((far&old&~wrong).sum()),far_damaged=int((far&~old&wrong).sum()))
    return t


def iou(t):
    return t['tp']/max(1,t['tp']+t['fp']+t['fn'])


def summarize(totals):
    by_mode = {k:dict(t,final_iou=iou(t),boundary_f1_2px=boundary_score(t)) for k,t in totals.items()}
    for row in by_mode.values():
        row['far_recall']=row['far_repaired']/max(1,row['far_errors'])
        row['far_precision']=row['far_repaired']/max(1,row['far_repaired']+row['far_damaged'])
    fixed = sum(totals[m]['repaired'] for m in MODES)
    bad = sum(totals[m]['damaged'] for m in MODES)
    return dict(by_mode=by_mode,clean_iou=iou(totals['clean']),
                final_corrupted_macro_iou=sum(iou(totals[m]) for m in MODES)/4,
                final_corrupted_boundary_f1_2px=sum(boundary_score(totals[m]) for m in MODES)/4,
                repaired=fixed,damaged=bad,net=fixed-bad,edit_precision=fixed/max(1,fixed+bad))


@torch.inference_mode()
def audit(model,ds,loader,rule,folder,device):
    model.eval()
    folder.mkdir(exist_ok=True)
    totals = {k:{m:Counter() for m in MODES5} for k in ('direct','calibrated','first')}
    initial = {m:Counter() for m in MODES5}
    zero = Counter()
    bymode = Counter()
    selected = {}
    latencies=[]
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    with (folder/'cases.jsonl').open('w') as out:
        for i,batch in enumerate(loader):
            mode = batch['mode'][0]
            bymode[mode]+=1
            prior,ref,valid = arrays(batch)
            start = time.perf_counter()
            p,first = predict(model,batch,device)
            if i>=5:
                latencies.append((time.perf_counter()-start)*1000)
            if not np.isfinite(p).all():
                raise FloatingPointError('Nonfinite audit probability')
            pred = rule_mask(prior,p,rule)
            totals['first'][mode].update(counts(rule_mask(prior,first,rule),prior,ref,valid,False))
            ini = counts(prior,prior,ref,valid,False)
            initial[mode].update(ini)
            raw = counts(p>=.5,prior,ref,valid,False)
            totals['direct'][mode].update(raw)
            final = counts(pred,prior,ref,valid)
            if mode=='missing' and 'instances' in batch:
                final.update(coverage(batch['instances'][0].numpy(),prior,pred,valid))
            totals['calibrated'][mode].update(final)
            if mode=='clean':
                rgb_probe,_ = predict(model,dict(batch,prior=torch.zeros_like(batch['prior'])),device)
                zero.update(counts(rgb_probe>=.5,prior,ref,valid,False))
            row = dict(index=i,source=batch['source'][0],group=batch['group'][0],
                       seed=int(batch['seed'][0]),mode=mode,initial_iou=iou(ini),final_iou=iou(final),
                       gain=iou(final)-iou(ini),**final)
            print(json.dumps(row,ensure_ascii=False),file=out)
            for kind,value in [('worst',-row['gain']),('best',row['gain'])]:
                key = mode+'_'+kind
                if key not in selected or value>selected[key]['rank']:
                    selected[key]=dict(rank=value,**row)
                    pixels = (batch['rgb'][0].permute(1,2,0).numpy()*255).round().astype(np.uint8)
                    error = np.zeros_like(pixels)
                    error[pred&ref&valid] = [27,175,144]
                    error[pred&~ref&valid] = [230,88,68]
                    error[~pred&ref&valid] = [87,130,227]
                    panels = [pixels]+[np.repeat(x[...,None],3,axis=-1).astype(np.uint8)*255
                                       for x in (prior,pred,ref)]+[error]
                    Image.fromarray(np.concatenate(panels,axis=1)).save(folder/(key+'.png'))
    if any(bymode[m]!=len(loader.dataset)//5 for m in MODES5):
        raise ValueError('Missing audit modes')
    initial_iou = sum(iou(initial[m]) for m in MODES)/4
    if abs(initial_iou-INPUTS[ds])>0.00001:
        raise ValueError(f'Audit distribution changed {ds}: {initial_iou}')
    direct = dict(iou=sum(iou(totals['direct'][m]) for m in MODES)/4,clean=iou(totals['direct']['clean']))
    first_iou=sum(iou(totals['first'][m]) for m in MODES)/4
    return dict(first_iou=first_iou,initial_iou=initial_iou,episodes=bymode,direct=direct,calibrated=summarize(totals['calibrated']),
                zero_prior_probe_iou=iou(zero),median_transfer_and_forward_ms=float(np.median(latencies)) if latencies else None,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None,
                panels=selected)


def coverage(inst,prior,pred,valid):
    # Fraction of fully omitted instances with >=50% of their valid area recovered.
    # WHU/Inria IDs denote connected components, not guaranteed building instances.
    n=int(inst.max())+1
    area=np.bincount(inst[valid],minlength=n)
    before=np.bincount(inst[valid&prior],minlength=n)
    after=np.bincount(inst[valid&pred],minlength=n)
    missed=(area>0)&(before==0)
    missed[0]=False
    return dict(omitted=int(missed.sum()),recovered_half=int((missed&(2*after>=area)).sum()))
