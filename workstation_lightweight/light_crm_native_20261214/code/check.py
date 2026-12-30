"""Validate sources without GPU use. No model selection or training."""
import os
from pathlib import Path
import json

import torch
from PIL import Image

from native import records, NativeSet, evaluate_loaders, SIZES, digest, TRAIN, EXTERNAL_HASH, BONAI_HASH
from model import CRMCorrector


def load_data():
    return records(Path(os.environ['CRM_CACHE']), Path(os.environ['CRM_IMAGES']), Path('native_manifest.json'))


def write_json(path,value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def signature():
    folder = Path(__file__).resolve().parent
    return {p.name:digest(p) for p in sorted(folder.iterdir()) if p.suffix in ('.py','.json','.sh') and not p.name.startswith('.')}


def preflight():
    data = load_data()
    n = sum(p.numel() for p in CRMCorrector().parameters())
    if n != 8563524:
        raise ValueError(n)
    report = dict(parameters=n,bonai=BONAI_HASH,external=EXTERNAL_HASH,sources=signature(),splits={})
    for split, parts in data.items():
        info = {}
        for ds,rows in parts.items():
            for r in rows:
                with Image.open(r['path']) as im:
                    if im.size != (SIZES[ds],)*2:
                        raise ValueError(r['path'])
                if ds=='bonai':
                    if not Path(r['mask']).is_file():
                        raise FileNotFoundError(r['mask'])
                else:
                    with Image.open(r['mask']) as im:
                        if im.size != (SIZES[ds],)*2:
                            raise ValueError(r['mask'])
            ds_obj = NativeSet(rows,ds,0 if split=='train' else None,shift=True)
            b = next(iter(torch.utils.data.DataLoader(ds_obj,batch_size=4 if ds=='whu' else 1)))
            for k in ['rgb','prior','target','valid','flow']:
                if not torch.is_tensor(b[k]) or b[k].dtype!=torch.float32 or not torch.isfinite(b[k]).all():
                    raise TypeError(f'{ds}/{split}: {k}')
            info[ds] = dict(pool=len(rows),episodes=len(ds_obj),batch=list(b['rgb'].shape),flow=list(b['flow'].shape))
        report['splits'][split]=info
        print(split,info)
    # Model execution here is CPU inference only, on a real training sample per size.
    m = CRMCorrector().eval()
    with torch.inference_mode():
        for ds, rows in data['train'].items():
            one = NativeSet(rows,ds,0)[0]
            p = m.predict_prob(one['rgb'][None],one['prior'][None])
            if not torch.isfinite(p).all() or tuple(p.shape)!=(1,1,SIZES[ds],SIZES[ds]):
                raise RuntimeError(ds)
    write_json('preflight.json',report)
    print('CPU preflight passed')


if __name__=='__main__':
    preflight()
