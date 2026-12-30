"""Derive paired geographic uncertainty, boundary metrics and a browsable QA report."""
from diagnose import *
from collections import defaultdict
from metrics import boundary_counts,boundary_score
cfg=json.loads((ROOT/'tasks/correction/unet_baseline/configs/staged_v1.json').read_text());data,_=load(cfg);val=data['validation'];cases=validation_cases(val,cfg['seed'])
meta=json.loads((ROOT/cfg['source_data_dir']/'data_manifest.json').read_text())['splits']['validation']['patches'];groups=sorted(set(m['group'] for m in meta))
h=np.stack([val['instances'][c['index']]>0 for c in cases]);v=np.stack([val['valid'][c['index']] for c in cases])
preds=dict(np.load(OUT/'scale_predictions.npz'));preds.update(dict(np.load(OUT/'prior_intervention_predictions.npz')));metrics={};group_counts={}
for name,p in preds.items():
    group_counts[name]={g:{k:np.zeros(3,dtype=np.int64) for k in ['clean','dirty']} for g in groups};bc={k:defaultdict(int) for k in ['clean','dirty']}
    for j,c in enumerate(cases):
        kind='clean' if c['mode']=='clean' else 'dirty';cnt=counts(p[j],h[j],v[j]);g=meta[c['index']]['group'];group_counts[name][g][kind]+=np.array([cnt[k] for k in ['tp','fp','fn']])
        for k,value in boundary_counts(h[j],p[j],v[j],tolerance=2).items():bc[kind][k]+=value
    metrics[name]={k:{'boundary_f1_2px':boundary_score(cnt)} for k,cnt in bc.items()}
def score(name,sample,kind):
    cnt=np.sum([group_counts[name][g][kind] for g in sample],axis=0);return float(cnt[0]/cnt.sum())
rng=np.random.default_rng(20261026);samples=rng.choice(groups,(2000,len(groups)),replace=True);ci={}
for name in preds:
    ci[name]={}
    for kind in ['clean','dirty','balanced']:
        def s(n,gs):return .5*(score(n,gs,'clean')+score(n,gs,'dirty')) if kind=='balanced' else score(n,gs,kind)
        delta=np.array([100*(s(name,gs)-s('B',gs)) for gs in samples]);ci[name][kind]={'delta_pp':100*(s(name,groups)-s('B',groups)),'ci95_pp':np.percentile(delta,[2.5,97.5]).tolist()}
write('additional_metrics.json',{'scope':'Post-hoc exploratory development evidence; same 8 geographic groups, 2000 paired bootstrap draws; not independent confirmation or SOTA','boundary_f1_tolerance2px':metrics,'paired_geography_bootstrap':ci})
# Preserve model weights, dataset and baseline modules. Hash only analysis-owned outputs and key immutable inputs.
paths=[p for p in OUT.iterdir() if p.is_file() and not p.name.startswith('._') and p.name!='artifact_hashes.json']
paths += [ROOT/cfg['output_root']/s/n for s in ['baseline','control','zoom'] for n in ['best.pt','last.pt']]
paths += [ROOT/cfg['source_data_dir']/f'{s}.npz' for s in ['train','validation']]
write('artifact_hashes.json',{str(p.relative_to(ROOT)):digest(p) for p in paths})
print(json.dumps({n:{k:round(m[k]['boundary_f1_2px']*100,3) for k in ['clean','dirty']} for n,m in metrics.items()}))
