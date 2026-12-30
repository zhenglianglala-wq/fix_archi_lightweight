"""Post-hoc Z diagnosis; immutable model/data, fixed recorded ROIs, no H in inference."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import torch
from scipy.ndimage import binary_dilation,binary_erosion
ROOT=Path('/Volumes/zhengliangl/architecture'); OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tasks/correction/unet_baseline'))
from paired_data import load,validation_cases
from infer_unet import load_model
from unet_model import crop_batch,paste_residual
from summarize_stages import panel,show,error_image

def write(name,value): (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def counts(p,h,v):
    tp=int((p&h&v).sum());fp=int((p&~h&v).sum());fn=int((~p&h&v).sum())
    return dict(tp=tp,fp=fp,fn=fn,iou=tp/max(1,tp+fp+fn))

def main():
    torch.set_num_threads(4);device='mps' if torch.backends.mps.is_available() else 'cpu'
    cfg=json.loads((ROOT/'tasks/correction/unet_baseline/configs/staged_v1.json').read_text())
    data,manifest=load(cfg);val=data['validation'];cases=validation_cases(val,cfg['seed']);run=ROOT/cfg['output_root']
    meta=json.loads((ROOT/cfg['source_data_dir']/'data_manifest.json').read_text())['splits']['validation']['patches']
    h=np.stack([val['instances'][c['index']]>0 for c in cases]);v=np.stack([val['valid'][c['index']] for c in cases]);a=np.stack([c['prior']>=.5 for c in cases])
    b=np.load(run/'control/validation_predictions.npz')['masks'];z=np.load(run/'zoom/validation_predictions.npz')['masks']
    traces=json.loads((run/'zoom/observation_trace.json').read_text());roi=np.zeros_like(b);traces_by_case={i:[] for i in range(len(cases))}
    for event in traces:
        i=event['case_index'];x0,y0,x1,y1=event['box'];roi[i,y0:y1,x0:x1]=True;traces_by_case[i].append(event)
    modes=['clean','shift','partial','missing','mixed'];stats={};rows=[]
    band=np.stack([binary_dilation(x^binary_erosion(x,border_value=0),iterations=3) for x in h])
    for mode in [*modes,'dirty']:
        ids=[j for j,c in enumerate(cases) if (c['mode']!='clean' if mode=='dirty' else c['mode']==mode)]
        p,q,t,valid,prior,r,bd=[x[ids] for x in [b,z,h,v,a,roi,band]]
        good=(p!=t)&(q==t)&valid;bad=(p==t)&(q!=t)&valid;err=(p!=t)&valid
        stats[mode]={'prior':counts(prior,t,valid),'B':counts(p,t,valid),'Z':counts(q,t,valid),
          'fixed_pixels':int(good.sum()),'damaged_pixels':int(bad.sum()),
          'B_error_pixels':int(err.sum()),'B_errors_covered_by_selected_ROI':int((err&r).sum()),
          'B_correct_fraction_inside_ROI':float(((p==t)&valid&r).sum()/max(1,(valid&r).sum())),
          'damaged_returning_to_wrong_input_prior':int((bad&(prior!=t)&(q==prior)).sum()),
          'damaged_despite_correct_input_prior':int((bad&(prior==t)).sum()),
          'within_3px_reference_boundary':{'B_errors':int((err&bd).sum()),'fixed':int((good&bd).sum()),'damaged':int((bad&bd).sum())},
          'beyond_3px_reference_boundary':{'B_errors':int((err&~bd).sum()),'fixed':int((good&~bd).sum()),'damaged':int((bad&~bd).sum())}}
        stats[mode]['delta_iou_pp']=100*(stats[mode]['Z']['iou']-stats[mode]['B']['iou'])
    for j,c in enumerate(cases):
        cb=counts(b[j],h[j],v[j]);cz=counts(z[j],h[j],v[j]);rows.append({'case':j,'mode':c['mode'],'patch':c['index'],'source':meta[c['index']],
          'B':cb,'Z':cz,'delta_iou_pp':100*(cz['iou']-cb['iou']),'fixed':int(((b[j]!=h[j])&(z[j]==h[j])&v[j]).sum()),
          'damaged':int(((b[j]==h[j])&(z[j]!=h[j])&v[j]).sum())})
    write('saved_prediction_diagnosis.json',{'scope':'64 validation patches from 8 images/8 geographic groups; H is nominal public roof reference; no test used',
          'stats':stats,'cases':rows,'zoom_scales':sorted(set(x['scale'] for x in traces)), 'checkpoint_hashes':{s:digest(run/s/'best.pt') for s in ['baseline','control','zoom']}})
    histories={}
    for s in ['baseline','control','zoom']:
        histories[s]=[]
        for r in json.loads((run/s/'history.json').read_text()):
            groups=r['validation']['groups'];cl=groups['clean']['after']['roof_iou'];di=groups['dirty']['after']['roof_iou']
            histories[s].append({'step':r['step'],'clean_iou':cl,'dirty_iou':di,'balanced':.5*(cl+di)})
    write('training_curves.json',histories)
    print('SAVED_DIAGNOSIS',json.dumps(stats['dirty']),flush=True)
    # Replay the original selected boxes; varying only interpolation/encoder resolution.
    # They were generated from RGB+prior/model output only. H is used below solely for scoring.
    model,_=load_model(run/'control/best.pt',device);preds={};timings={};replay=[]
    for size in [128,256,512]:
        start=time.perf_counter();per_round=[[],[]]
        for start_case in range(0,len(cases),4):
            batch_cases=cases[start_case:start_case+4]
            rgb=torch.from_numpy(np.stack([val['rgb'][c['index']] for c in batch_cases]).transpose(0,3,1,2).copy()).to(device,dtype=torch.float32)/255
            prior=torch.from_numpy(np.stack([c['prior'] for c in batch_cases])[:,None].copy()).to(device,dtype=torch.float32)
            with torch.inference_mode():
                logits=model(rgb,prior)
                for rnd in range(2):
                    boxes=[]
                    for k in range(len(batch_cases)):
                        for event in traces_by_case[start_case+k]:
                            if event['round']==rnd:boxes.append({**event,'batch':k})
                    if boxes:
                        local=model(crop_batch(rgb,boxes,size),crop_batch(prior,boxes,size,'nearest'))
                        logits,_=paste_residual(logits,local-crop_batch(logits,boxes,size),boxes)
                    per_round[rnd].extend(logits.sigmoid().cpu().numpy()[:,0]>=.5)
        for rnd in range(2):preds[f'input{size}_round{rnd+1}']=np.asarray(per_round[rnd])
        timings[str(size)]=time.perf_counter()-start
        print('RESOLUTION',size,'seconds',timings[str(size)],flush=True)
    assert np.array_equal(preds['input128_round2'],z), 'Fixed-ROI replay must exactly reproduce saved Z masks'
    preds={'B':b,**preds};summary={}
    for name,p in preds.items():
        summary[name]={}
        for mode in [*modes,'dirty']:
            ids=[j for j,c in enumerate(cases) if (c['mode']!='clean' if mode=='dirty' else c['mode']==mode)]
            summary[name][mode]=counts(p[ids],h[ids],v[ids])
        summary[name]['balanced_iou']=.5*(summary[name]['clean']['iou']+summary[name]['dirty']['iou'])
    np.savez_compressed(OUT/'scale_predictions.npz',**preds)
    write('scale_probe.json',{'device':device,'source_checkpoint':str(run/'control/best.pt'),'checkpoint_sha256':digest(run/'control/best.pt'),
          'protocol':'Frozen B weights, exact recorded native ROI coordinates, original prior, same 2 rounds/paste/threshold; encoder input changes 128/256/512; no training. Context and observed native pixels fixed. Different interpolation, receptive field in native units and compute. Larger sizes not scale-matched trained.',
          'round_native_sides':[128,64],'input_sizes':[128,256,512],'round_scales':[[1,2],[2,4],[4,8]],
          'H_used_for_inference':False,'official_test_used':False,'original_Z_replay_exact':True,'seconds_for_all320cases':timings,'results':summary})
    # Fixed first dirty case plus strongest deterioration per dirty mode, explicitly disclosed.
    selected=[64]
    for mode in modes[1:]:
        j=min((r for r in rows if r['mode']==mode),key=lambda r:r['delta_iou_pp'])['case']
        if j not in selected:selected.append(j)
    panels=[];sources=[]
    for j in selected:
        c=cases[j];i=c['index'];rgb=val['rgb'][i];t=h[j];valid=v[j];ref=rgb.copy();ref[t^binary_erosion(t,border_value=0)]=[50,255,80]
        panels.append([(f"case {j}: {c['mode']}",ref),('input A',show(rgb,a[j],t)),(f"B {counts(b[j],t,valid)['iou']*100:.1f}%",show(rgb,b[j],t)),
          (f"Z 1/2x {counts(z[j],t,valid)['iou']*100:.1f}%",error_image(rgb,z[j],t,valid)),
          (f"Z 2/4x {counts(preds['input256_round2'][j],t,valid)['iou']*100:.1f}%",error_image(rgb,preds['input256_round2'][j],t,valid)),
          (f"Z 4/8x {counts(preds['input512_round2'][j],t,valid)['iou']*100:.1f}%",error_image(rgb,preds['input512_round2'][j],t,valid))])
        sources.append({'case':j,'mode':c['mode'],'selection':'fixed first shift case' if j==64 else 'largest Z vs B IoU decrease within this dirty mode','source':meta[i],'trace':traces_by_case[j]})
    panel(['RGB / reference green','Existing roof label','B conditional U-Net','Z errors red FP/cyan FN','Larger encoder: 256','Larger encoder: 512'],panels,OUT/'diagnostic_cases.png')
    write('figure_sources.json',sources)
    print('SCALE_RESULTS',json.dumps({k:{m:round(s[m]['iou']*100,4) for m in ['clean','dirty']} for k,s in summary.items()}),flush=True)

if __name__=='__main__': main()
