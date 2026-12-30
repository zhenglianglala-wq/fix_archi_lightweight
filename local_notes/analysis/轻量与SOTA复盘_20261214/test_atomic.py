"""Reproduce the import boundary using actual functions without launching training."""
import ast,contextlib,difflib
from pathlib import Path
import numpy as np,torch
D=Path(__file__).resolve().parent
L=D/'raw/roof_correction/lightweight'
a=next(L.glob('atomic*/code/atomic_roof_shift/train_atomic.py'))
b=next(L.glob('roof_light_iou76_r*/code/iterative_correction/data.py'))
def get(src,fn):
 body=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name==fn]
 assert len(body)==1
 env={'np':np,'torch':torch,'compute_v3_fixed_loss':loss}
 exec(compile(ast.Module(body=body,type_ignores=[]),fn,'exec'),env)
 return env[fn]
def loss(out,*args):
 assert len(args)==6 and all(isinstance(x,torch.Tensor) and x.dtype==torch.float32 for x in args)
 return args[0].sum()
class Probe:
 def forward_full(self,rgb,prior):
  assert rgb.shape[1]==3
  return {'raft_out':{'dense_aligned_prior':prior}}
old=a.read_text()
new=old.replace('batch[key].to(device, non_blocking=True)','torch.as_tensor(batch[key], dtype=torch.float32).to(device, non_blocking=True)')
assert old!=new
f='纠错/代码/atomic_roof_shift/train_atomic.py'
assert (D.parents[2]/f).read_text()==old
(D/'atomic_numpy.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+f,'b/'+f)))
for batch,size in [(1,1024),(4,512)]:
 data={k:np.zeros((batch,3 if k=='rgb' else 1,size,size),np.float32) for k in ('rgb','initial','reference','valid')}
 for k in ('shift_target_s4','shift_active_s4','shift_weight_s4'):data[k]=np.zeros((batch,2 if 'target' in k else 1,size//4,size//4),np.float32)
 x=get(b.read_text(),'materialize_batch')(data)
 args=(Probe(),x,'cpu',contextlib.nullcontext())
 try:get(old,'train_batch')(*args)
 except AttributeError as exc: print(size,'original',exc)
 else:raise AssertionError()
 get(new,'train_batch')(*args)
 print(size,'patched 7-field CPU type check passed, no model or CUDA run')
