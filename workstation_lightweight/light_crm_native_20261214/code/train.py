"""GPU1 serial CRM ablations. Only calibration decisions propagate to the next run."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from check import load_data, signature, write_json
from model import CRMCorrector
from native import TRAIN, SIZES, SEED, training, evaluate_loaders, NativeSet
from scoring import calibrate, audit, CAL_CLEAN

STAGES = ('C0','C1_zero','C1_center','C2','C3','C4')
BASE = dict(grid='legacy',correlation=False,discovery=False,feedback=False)
MIN_EPOCHS, PATIENCE, MIN_GAIN = 10,5,.0001
ACCUM = 16
STEPS = math.ceil(sum(TRAIN.values())/ACCUM)
LR = .0003


def specs(stage,incumbent):
    if stage=='C0':
        return BASE.copy()
    if stage.startswith('C1_'):
        return dict(BASE,grid=stage.split('_')[1])
    return dict(incumbent,**{dict(C2='correlation',C3='discovery',C4='feedback')[stage]:True})


def wins(candidate,leader):
    if leader is None:
        return True
    return candidate['passed'] and (not leader['passed'] or candidate['macro']>leader['macro']+MIN_GAIN)


def read(path):
    return json.loads(Path(path).read_text())


def save(path,obj):
    tmp = path.with_suffix('.partial')
    torch.save(obj,tmp)
    os.replace(tmp,path)


def populate(device,options):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = CRMCorrector(**options).to(device)
    n = sum(p.numel() for p in model.parameters())
    if n>=20_000_000:
        raise RuntimeError(f'Parameter budget exceeded {n}')
    return model,n


def loss_for(model,batch,device):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
        inputs = [batch[k].to(device,non_blocking=True) for k in ('rgb','prior','target','valid')]
        flow = batch['flow'].to(device,non_blocking=True) if 'flow' in batch else None
        return model.compute_loss(*inputs,shift_target=flow)


def step(model,opt,n):
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(ACCUM/n)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)


def smoke(rows,device,options):
    # Disposable model. Real training always creates a new one with SEED.
    model,n = populate(device,options)
    opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    result = dict(parameters=n,loss={})
    for name,side in SIZES.items():
        pool = NativeSet(rows['train'][name],name,0,options['correlation'])
        micro = 4 if side==512 else 1
        batch = next(iter(torch.utils.data.DataLoader(pool,batch_size=micro)))
        loss = loss_for(model,batch,device)
        if not torch.isfinite(loss):
            raise FloatingPointError(name)
        loss.backward()
        step(model,opt,ACCUM)
        result['loss'][name] = float(loss.detach())
    result['probe'] = calibrate(model,evaluate_loaders(rows['calib'],1),device)
    return result


def lr_factor(update):
    # One native epoch of warmup, then clamped cosine in optimizer steps.
    if update<STEPS:
        return max(.1,(update+1)/STEPS)
    t = min(1.,(update-STEPS)/(49*STEPS))
    return .05+.95*.5*(1+math.cos(math.pi*t))


def run_epoch(model,loader,device,opt,sch):
    model.train()
    opt.zero_grad(set_to_none=True)
    seen=steps=acc=0
    loss_sum = torch.zeros((),device=device)
    for i,b in enumerate(loader,1):
        loss = loss_for(model,b,device)
        size = len(b['rgb'])
        (loss*(size/ACCUM)).backward()
        acc+=size
        seen+=size
        loss_sum+=loss.detach()*size
        if acc>=ACCUM or i==len(loader):
            step(model,opt,acc)
            sch.step()
            steps+=1
            acc=0
    if seen!=sum(TRAIN.values()) or steps!=STEPS:
        raise RuntimeError(f'Update budget changed: {seen}, {steps}')
    return float(loss_sum/seen)


def train(folder,rows,options,device,config):
    model,n = populate(device,options)
    opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt,lr_factor)
    last = folder/'last.pt'
    best = folder/'best.pt'
    epoch,stale,best_epoch,best_key = 0,0,0,(-1,-1.)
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
        loader = training(rows['train'],epoch,options['correlation'])
        avg_loss = run_epoch(model,loader,device,opt,sch)
        epoch+=1
        val = calibrate(model,quick,device)
        key = (int(val['passed']),val['score'])
        if key[0]>best_key[0] or (key[0]==best_key[0] and key[1]>best_key[1]+MIN_GAIN):
            best_key,best_epoch,stale = key,epoch,0
            save(best,dict(model=model.state_dict(),epoch=epoch,config=config))
        else:
            stale+=1
        entry=dict(epoch=epoch,steps=sch.last_epoch,loss=avg_loss,lr=opt.param_groups[0]['lr'],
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


def run_stage(stage,rows,options,device,parent):
    folder = Path('runs')/stage
    folder.mkdir(exist_ok=True)
    report_path = folder/'final_report.json'
    cfg=dict(stage=stage,parent_config_from=parent,model=options,source_hashes=signature(),seed=SEED,
             init='random',native=SIZES,samples_per_epoch=TRAIN,steps_per_epoch=STEPS,
             min_epochs=MIN_EPOCHS,patience=PATIENCE,max_epochs=None,lr=LR,
             clean_calibration=CAL_CLEAN,clean_audit=.98,teacher=False,distillation=False)
    if (folder/'config.json').exists() and read(folder/'config.json')!=cfg:
        raise RuntimeError(f'{stage}: incompatible previous run')
    if report_path.exists():
        return read(folder/'calibration.json')
    write_json(folder/'config.json',cfg)
    print('Smoke',stage,options)
    write_json(folder/'gpu_smoke.json',smoke(rows,device,options))
    torch.cuda.empty_cache()
    print('Training',stage)
    model,best_epoch = train(folder,rows,options,device,cfg)
    n = sum(p.numel() for p in model.parameters())
    cal = calibrate(model,evaluate_loaders(rows['calib']),device)
    write_json(folder/'calibration.json',cal)
    result = {}
    for name,loader in evaluate_loaders(rows['audit']).items():
        result[name]=audit(model,name,loader,cal['rules'][name],folder/name,device)
        write_json(folder/name/'summary.json',result[name])
    metric = sum(r['calibrated']['final_corrupted_macro_iou'] for r in result.values())/3
    passed = cal['passed'] and all(r['calibrated']['clean_iou']>=.98 for r in result.values())
    write_json(report_path,dict(config=cfg,parameters=n,best_epoch=best_epoch,calibration=cal,
               datasets=result,initial_macro=sum(r['initial_iou'] for r in result.values())/3,
               corrected_macro=metric,passed_clean_gate=passed))
    print('Audit',stage,metric,passed)
    return cal


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Require a single assigned GPU')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=os.environ.get('CRM_GPU1_UUID') or not os.environ.get('CRM_GPU1_UUID'):
        raise RuntimeError('GPU1 identity mismatch')
    if read('preflight.json')['sources']!=signature():
        raise RuntimeError('Sources changed after preflight')
    device = torch.device('cuda:0')
    rows = load_data()
    winner,leader,options = None,None,BASE
    trail=[]
    for stage in STAGES:
        candidate=specs(stage,options)
        parent = None if stage=='C0' else 'C0' if stage.startswith('C1_') else winner
        cal = run_stage(stage,rows,candidate,device,parent)
        if wins(cal,leader):
            winner,leader,options = stage,cal,candidate
        trail.append(dict(stage=stage,parent=parent,options=candidate,calibration=cal,retained=winner))
        write_json('selection.json',trail)
        torch.cuda.empty_cache()
    write_json('completed.json',dict(stages=STAGES,calibration_winner=winner if leader['passed'] else None))


if __name__=='__main__':
    main()
