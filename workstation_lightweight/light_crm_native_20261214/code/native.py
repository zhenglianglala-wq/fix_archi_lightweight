"""Native dimensions, fixed group membership, deterministic training and audit events."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from protocol import MODES, corrupt_mild_85

SEED = 20261202
SIZES = dict(bonai=1024, whu=512, inria=1024)
TRAIN = dict(bonai=2412, whu=1600, inria=800)
INPUTS = dict(bonai=.752916, whu=.747678, inria=.767456)
EXCLUDED = 'L18_107040_219552'
EXTERNAL_HASH = '95a7b600b43e2ca76de2dcce77ea8c0db3ca23f5338c0c7d510f20a23907eed0'
BONAI_HASH = 'acbc3071b08d73a85b2ed9e62532cea694a35aa8cde85a787b92424b97eedc70'
MODES5 = (*MODES, 'clean')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Changed manifest {path}')
    return json.loads(path.read_text())


def records(cache, images, manifest):
    ext = checked(manifest, EXTERNAL_HASH)
    data = checked(cache / 'manifest.json', BONAI_HASH)['splits']
    split = json.loads(Path(__file__).with_name('partition.json').read_text())
    out = {s: {} for s in ('train','calib','audit')}
    for s, key in zip(out, ('train','calib','val')):
        wanted = None if s == 'train' else set(split['calibration_groups' if s == 'calib' else 'audit_groups'])
        src = data['train' if s == 'train' else 'validation']
        out[s]['bonai'] = [dict(r, path=str(images/r['image']), mask=str(cache/r['cache_file']), index=i)
                           for i,r in enumerate(src) if r['group'] != EXCLUDED and (wanted is None or r['group'] in wanted)]
        for ds in ('whu','inria'):
            out[s][ds] = [dict(r,path=r['image'],index=i) for i,r in enumerate(ext[f'{ds}_{key}'])]
    for ds, counts in dict(bonai=[2412,288,288], whu=[4701,120,300], inria=[2085,139,292]).items():
        ids = set()
        for s, count in zip(out,counts):
            rows = out[s][ds]
            names = {r['path'] for r in rows}
            groups = {r['group'] if ds=='bonai' else Path(r['path']).stem.split('_')[0]
                      if ds=='inria' else Path(r['path']).stem for r in rows}
            if len(rows)!=count or len(names)!=count or ids & groups:
                raise ValueError(f'{s}/{ds} invalid split or overlap')
            ids.update(groups)
    return out


class NativeSet(Dataset):
    def __init__(self, rows, ds, epoch=None, shift=False):
        self.ds, self.epoch, self.shift = ds, epoch, shift
        self.seed = SEED + (dict(bonai=0,whu=301,inria=401) if epoch is None
                            else dict(bonai=0,whu=101,inria=202))[ds]
        if epoch is not None and len(rows)>TRAIN[ds]:
            indices = np.random.default_rng(self.seed+epoch*7919).choice(len(rows),TRAIN[ds],replace=False)
            rows = [rows[i] for i in sorted(indices)]
        self.rows = rows

    def __len__(self):
        return len(self.rows)*(5 if self.epoch is None else 1)

    def __getitem__(self, idx):
        training = self.epoch is not None
        pos, slot = (idx,0) if training else divmod(idx,5)
        rec = self.rows[pos]
        if training:
            seed = self.seed + self.epoch*10000019 + pos*(107 if self.ds=='bonai' else 131)
            rng = np.random.default_rng(seed)
            mode = 'clean' if rng.random()<.25 else MODES[int(rng.integers(4))]
        else:
            seed = self.seed + 777 + rec['index']*1009
            mode = MODES5[slot]
        side = SIZES[self.ds]
        with Image.open(rec['path']) as im:
            rgb = np.asarray(im.convert('RGB'))
        if self.ds=='bonai':
            with np.load(rec['mask']) as a:
                inst, valid = a['instances'], a['valid'].astype(bool)
                if training:
                    # Match legacy RNG consumption for flips. No cropping.
                    centers = a['centers']
                    if len(centers):
                        rng.integers(len(centers))
                    rng.random(2)
        else:
            with Image.open(rec['mask']) as im:
                m = np.asarray(im)
                if m.ndim==3:
                    m = m[...,0]
                inst = label(m>0,structure=np.ones((3,3),np.int32))[0]
                valid = np.ones_like(inst,bool)
        if rgb.shape!=(side,side,3) or inst.shape!=(side,side) or valid.shape!=inst.shape:
            raise ValueError(f"Wrong native dimensions {rec['path']}")
        event_seed = seed + 9000001 + MODES5.index(mode)*101
        prior, events = corrupt_mild_85(inst,valid,np.random.default_rng(event_seed),mode)
        item = dict(rgb=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255,
                    prior=torch.from_numpy(prior)[None], target=torch.from_numpy(inst>0)[None].float(),
                    valid=torch.from_numpy(valid)[None].float(), mode=mode, source=rec['image'],
                    group=rec.get('group',rec.get('tile',Path(rec['image']).stem.split('_')[0] if self.ds=='inria' else Path(rec['image']).stem)),seed=event_seed)
        if self.shift:
            # Backward sampler pulls from the displaced source at (x+dx, y+dy).
            flow = np.zeros((3,side//4,side//4),np.float32)
            ids = inst[2::4,2::4]
            for event in events:
                if event['action']=='shift':
                    hit = ids==event['instance']
                    flow[0,hit], flow[1,hit], flow[2,hit] = event['dx'],event['dy'],1
            item['flow']=torch.from_numpy(flow)
        if training:
            axes = [ax for ax in (-1,-2) if rng.random()<.5]
            if axes:
                item = {k: v.flip(axes) if torch.is_tensor(v) else v for k,v in item.items()}
                if self.shift:
                    for ax in axes:
                        item['flow'][-1-ax].neg_()
        return item


def evaluate_loaders(rows, limit=None):
    result = {}
    for name in SIZES:
        ds = NativeSet(rows[name],name)
        if limit:
            # Fixed subset of whole images, all five modes kept together.
            ids = np.linspace(0,len(ds)//5-1,min(limit,len(ds)//5),dtype=int)
            ds = Subset(ds,[int(i)*5+j for i in ids for j in range(5)])
        result[name] = DataLoader(ds,batch_size=1,num_workers=0)
    return result


def schedule(rows,epoch):
    # Homogeneous microbatches. The trainer normalizes the final partial update.
    # Bundle 4 equally sized work units per optimizer step. Keep 4 WHU or 4 native large
    # images together as a unit, but only co-batch WHU so 1024 VRAM stays bounded.
    large = ['bonai']*TRAIN['bonai'] + ['inria']*TRAIN['inria']
    rng = random.Random(SEED+epoch)
    rng.shuffle(large)
    units = [large[i:i+4] for i in range(0,len(large),4)] + [['whu']]*(TRAIN['whu']//4)
    rng.shuffle(units)
    return [name for unit in units for name in unit]


def training(rows, epoch, shift, workers=2):
    parts = [NativeSet(rows[k],k,epoch,shift) for k in SIZES]
    batches = []
    offset = 0
    indices = {}
    for k,part in zip(SIZES,parts):
        if len(part)!=TRAIN[k]:
            raise ValueError('Truncated training pool')
        indices[k]=list(range(offset,offset+len(part)))
        random.Random(SEED+epoch+offset).shuffle(indices[k])
        offset+=len(part)
    for k in schedule(rows,epoch):
        batches.append([indices[k].pop() for _ in range(4 if k=='whu' else 1)])
    options = dict(prefetch_factor=2,multiprocessing_context='spawn') if workers else {}
    return DataLoader(torch.utils.data.ConcatDataset(parts),batch_sampler=batches,num_workers=workers,
                      pin_memory=workers>0,**options)
