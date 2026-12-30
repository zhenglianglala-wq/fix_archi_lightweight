"""One native X variant per process. Audit data never enter checkpoint selection."""
import argparse, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch
from check import load_data, signature, write_json, build, STAGES
from discovery import discovery_loss
from losses import compute_cascade_step_loss
from native import TRAIN, SIZES, training, evaluate_loaders, NativeSet
from scoring import calibrate, audit, CAL_CLEAN

SEED=20261214
MIN_EPOCHS,PATIENCE,MIN_GAIN=10,5,.0001
ACCUM=16
STEPS=math.ceil(sum(TRAIN.values())/ACCUM)
LR=1.5e-4

def read(path):
    return json.loads(Path(path).read_text())

def save(path,obj):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def populate(device,stage):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model=build(stage).to(device)
    return model,sum(p.numel() for p in model.parameters())

def backward(model,batch,device):
    def get(k):
        return batch[k].to(device,non_blocking=True) if k in batch else None
    rgb,prior,y,valid,off,fac,has=map(get,('rgb','prior','target','valid','offset','facade','has_phys'))
    amp=lambda: torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda')
    scale=len(rgb)/ACCUM
    with amp():
        one,ctx=model.forward_step1(rgb,prior,return_3d=True)
    loss1=compute_cascade_step_loss(one,prior,y,valid,off,fac,has,True)
    (.4*loss1*scale).backward()
    feedback={k:one[k].detach() for k in ('l1','l4','l8')}
    del one
    with amp():
        two=model.forward_step2(ctx,feedback,return_3d=False)
    loss2=compute_cascade_step_loss(two,prior,y,valid,off,fac,has,False)
    if 'proposal' in two:
        loss2=loss2+discovery_loss(two['proposal'],prior,y,valid)
    (loss2*scale).backward()
    return .4*loss1.detach()+loss2.detach()

def step(model,opt,n):
    if not 0<n<=ACCUM:
        raise ValueError(f'invalid accumulated samples {n}')
    # Each microbatch already contributed its mean times batch_size/16.
    # Renormalize a partial window before clipping, including the final 12 samples.
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(ACCUM/n)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)

def smoke(rows,device,stage,micro):
    model,n=populate(device,stage)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    result=dict(parameters=n,backbone=model.backbone_info,loss={},shapes={})
    torch.cuda.reset_peak_memory_stats()
    for name,side in SIZES.items():
        ds=NativeSet(rows['train'][name],name,0)
        b=next(iter(torch.utils.data.DataLoader(ds,batch_size=4 if side==512 else micro)))
        result['shapes'][name]=list(b['rgb'].shape)
        loss=backward(model,b,device)
        if not torch.isfinite(loss):
            raise FloatingPointError(name)
        step(model,opt,len(b['rgb']))
        result['loss'][name]=float(loss)
    result['probe']=calibrate(model,evaluate_loaders(rows['calib'],1),device)
    result['peak_mib']=torch.cuda.max_memory_allocated()/2**20
    return result

def lr_factor(update):
    if update<STEPS:
        return max(.1,(update+1)/STEPS)
    t=min(1.,(update-STEPS)/(40*STEPS))
    return .05+.95*.5*(1+math.cos(math.pi*t))

def run_epoch(model,loader,device,opt,sch):
    model.train()
    opt.zero_grad(set_to_none=True)
    seen=acc=0
    windows=[]
    loss_sum=torch.zeros((),device=device)
    for i,b in enumerate(loader,1):
        size=len(b['rgb'])
        if acc+size>ACCUM:
            raise RuntimeError('Window overshoot')
        loss=backward(model,b,device)
        acc+=size
        seen+=size
        loss_sum+=loss*size
        if acc==ACCUM or i==len(loader):
            step(model,opt,acc)
            sch.step()
            windows.append(acc)
            acc=0
    total=sum(TRAIN.values())
    full,tail=divmod(total,ACCUM)
    if seen!=total or windows!=[ACCUM]*full+([tail] if tail else []):
        raise RuntimeError(f'Update budget changed: {seen}, {len(windows)}')
    return float(loss_sum/seen)

def train(folder,rows,options,device,config):
    model,n = populate(device,options)
    opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt,lr_factor)
    last = folder/'last.pt'
    best = folder/'best.pt'
    epoch,stale,best_epoch,best_key = 0,0,0,(-1,-float("inf"))
    history=[]
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=False)
        if state['config']!=config:
            raise ValueError('Resume configuration mismatch')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        sch.load_state_dict(state['scheduler'])
        history = state['history']
        epoch,stale,best_epoch,best_key = (state[k] for k in ['epoch','stale','best_epoch','best_key'])
        del state
    quick = evaluate_loaders(rows['calib'],24)
    while epoch<MIN_EPOCHS or stale<PATIENCE:
        t0 = time.monotonic()
        torch.manual_seed(SEED+epoch)
        loader = training(rows['train'],epoch,config['micro1024'])
        avg_loss = run_epoch(model,loader,device,opt,sch)
        epoch+=1
        val = calibrate(model,quick,device)
        key = (int(val['passed']),val['score'])
        if key[0]>best_key[0] or (key[0]==best_key[0] and key[1]>best_key[1]+MIN_GAIN):
            best_key,best_epoch,stale = key,epoch,0
            save(best,dict(model=model.state_dict(),epoch=epoch,config=config))
        else:
            stale+=1
        entry=dict(epoch=epoch,steps=sch.last_epoch,updates=STEPS,full_windows=sum(TRAIN.values())//ACCUM,tail_samples=sum(TRAIN.values())%ACCUM,loss=avg_loss,lr=opt.param_groups[0]['lr'],
                   quick_calibration=val,stale=stale,best_epoch=best_epoch,seconds=round(time.monotonic()-t0,1))
        history.append(entry)
        save(last,dict(config=config,epoch=epoch,stale=stale,best_epoch=best_epoch,best_key=best_key,
                       model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),history=history))
        tmp = folder/'history.tmp'
        tmp.write_text(''.join(json.dumps(e)+'\n' for e in history))
        tmp.replace(folder/'history.jsonl')
        print(folder.name,json.dumps(entry),flush=True)
    state = torch.load(best,map_location='cpu',weights_only=False)
    if state['epoch']!=best_epoch or state['config']!=config:
        raise RuntimeError('Checkpoint mismatch')
    model.load_state_dict(state['model'])
    return model,best_epoch


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=STAGES)
    ap.add_argument('--micro',type=int,choices=(1,2,4),required=True)
    args=ap.parse_args()
    stage=args.stage
    device=torch.device('cuda:0')
    if (torch.cuda.device_count()!=1 or not os.environ.get('X_GPU_UUID') or
        os.environ.get('CUDA_VISIBLE_DEVICES')!=os.environ['X_GPU_UUID']):
        raise RuntimeError('GPU1 assignment mismatch')
    pre=read('preflight.json')
    if pre['sources']!=signature():
        raise RuntimeError('Source mismatch')
    rows=load_data()
    folder=Path('runs')/stage
    folder.mkdir(exist_ok=True)
    cfg=dict(stage=stage,source_hashes=pre['sources'],parameters=pre['parameters'][stage],
             seed=SEED,native=SIZES,samples_per_epoch=TRAIN,steps_per_epoch=STEPS,
             micro1024=args.micro,bonai_only=True,accum=ACCUM,lr=LR,min_epochs=MIN_EPOCHS,
             patience=PATIENCE,max_epochs=None,clean_calibration=CAL_CLEAN,clean_audit=.98,
             manifest_hash=pre['external'],teacher=False,distillation=False)
    if (folder/'config.json').exists() and read(folder/'config.json')!=cfg:
        raise RuntimeError('Incompatible resume')
    if (folder/'final_report.json').exists():
        return
    print('Native GPU smoke',stage,args.micro)
    try:
        info=smoke(rows,device,stage,args.micro)
    except torch.cuda.OutOfMemoryError:
        if (folder/'config.json').exists():
            raise
        raise SystemExit(42)
    write_json(folder/'gpu_smoke.json',info)
    torch.cuda.empty_cache()
    if info['parameters']!=cfg['parameters']:
        raise ValueError('Parameter mismatch')
    write_json(folder/'config.json',cfg)
    model,best=train(folder,rows,stage,device,cfg)
    cal=calibrate(model,evaluate_loaders(rows['calib']),device)
    write_json(folder/'calibration.json',cal)
    reports={}
    for name,ld in evaluate_loaders(rows['audit']).items():
        reports[name]=audit(model,name,ld,cal['rules'][name],folder/name,device)
        write_json(folder/name/'summary.json',reports[name])
    macro=sum(r['calibrated']['final_corrupted_macro_iou'] for r in reports.values())/len(reports)
    clean=min(r['calibrated']['clean_iou'] for r in reports.values())
    result=dict(config=cfg,parameters=cfg['parameters'],best_epoch=best,calibration=cal,
                datasets=reports,corrected_macro=macro,min_clean=clean,
                passed_clean_gate=cal['passed'] and clean>=.98)
    write_json(folder/'final_report.json',result)
    print('DONE',stage,macro,clean,result['passed_clean_gate'])

if __name__=='__main__':
    main()
