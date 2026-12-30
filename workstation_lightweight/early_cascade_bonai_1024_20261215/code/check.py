"""Read-only data and parameter validation, CPU only. Run at the suite root."""
import os
from pathlib import Path
import json
import torch
from PIL import Image
from native import records,NativeSet,SIZES,digest,TRAIN,EXTERNAL_HASH,BONAI_HASH
from models_x import build_x_model
from discovery import X5Discovery

STAGES=('x4','x2','x1','x5')

def build(stage):
    if stage not in STAGES:
        raise ValueError(stage)
    for key in ('X_HRNET','X_MAMBA','X_R50'):
        if not Path(os.environ[key]).is_file():
            raise FileNotFoundError(key)
    if stage=='x5':
        model=X5Discovery(os.environ['X_HRNET'])
    else:
        model=build_x_model(stage,pretrained_w32_file=os.environ['X_HRNET'],
               pretrained_r50_file=os.environ['X_R50'],pretrained_vmamba_file=os.environ['X_MAMBA'],
               vendor_dir=os.environ['VMAMBA_VENDOR_DIR'])
    info=model.backbone_info
    if 'fallback' in info or 'scratch' in info or model.count_infer_params()>=20_000_000:
        raise RuntimeError(info)
    if stage=='x2' and not model.encoder.base.load_report.get('loaded_tensors'):
        raise RuntimeError('No Mamba initialization')
    return model

def load_data():
    rows=records(Path(os.environ['CRM_CACHE']),Path(os.environ['CRM_IMAGES']),Path('native_manifest.json'))
    root=Path(os.environ['X_PHYS'])
    files=json.loads((root/'phys3d_index.json').read_text())['files']
    for r in rows['train']['bonai']:
        f=files.get(Path(r['image']).name)
        if f:
            r['phys']=str(root/f)
            if not Path(r['phys']).is_file():
                raise FileNotFoundError(f)
    return rows

def write_json(path,value):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def signature():
    folder=Path(__file__).resolve().parent
    return {p.name:digest(p) for p in sorted(folder.iterdir()) if p.suffix in ('.py','.json','.sh') and not p.name.startswith('.')}

def preflight():
    if torch.cuda.is_available():
        raise RuntimeError('Hide GPU during CPU preflight')
    data=load_data()
    report=dict(parameters={},backbone={},bonai=BONAI_HASH,external=EXTERNAL_HASH,sources=signature(),splits={},
                phys_records=sum(bool(r.get('phys')) for r in data['train']['bonai']))
    for stage in STAGES:
        m=build(stage)
        report['parameters'][stage]=m.count_infer_params()
        report['backbone'][stage]=m.backbone_info
        print(stage,report['parameters'][stage],m.backbone_info)
        if stage=='x5':
            m.eval()
            with torch.no_grad():
                p=m.predict_prob(torch.rand(1,3,128,128),torch.zeros(1,1,128,128))[1]
            assert p.shape==(1,1,128,128) and torch.isfinite(p).all()
        del m
    for split,parts in data.items():
        info={}
        for ds,rows in parts.items():
            for r in rows:
                for key in ('path','mask'):
                    if key=='mask' and ds=='bonai':
                        if not Path(r[key]).is_file():
                            raise FileNotFoundError(r[key])
                    else:
                        with Image.open(r[key]) as im:
                            if im.size!=(SIZES[ds],)*2:
                                raise ValueError(r[key])
            ds_obj=NativeSet(rows,ds,0 if split=='train' else None)
            b=next(iter(torch.utils.data.DataLoader(ds_obj,batch_size=4 if split=='train' else 1)))
            for k,t in b.items():
                if torch.is_tensor(t) and not torch.isfinite(t).all():
                    raise ValueError(k)
            info[ds]=dict(pool=len(rows),episodes=len(ds_obj),batch=list(b['rgb'].shape))
        report['splits'][split]=info
        print(split,info)
    write_json('preflight.json',report)
    print('CPU preflight passed')

if __name__=='__main__':
    preflight()
