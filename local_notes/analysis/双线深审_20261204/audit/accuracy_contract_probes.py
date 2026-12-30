from pathlib import Path
import sys,json,tempfile
import torch
from torch import nn
ROOT=Path('/Volumes/zhengliangl/architecture')
sys.path[:0]=[str(ROOT/'纠错/代码'),str(ROOT/'纠错/代码/region_guard')]
from overlock_dino_correction.model import OverLoCKDinoCorrector
from overlock_dino_correction.dinov3_vits16 import DINOv3ViTS16
from overlock_dino_correction.modules import compute_prior_distance_field
import overlock_dino_correction.train_overlock_dino as train

torch.set_num_threads(2)
result={}
# Same state + normalized feature output compared with installed timm 1.0.30.
import timm
torch.manual_seed(17)
ref=timm.create_model('vit_small_patch16_dinov3.lvd1689m',pretrained=False,dynamic_img_size=True).eval()
ours=DINOv3ViTS16().eval()
ours.load_state_dict(ref.state_dict(),strict=True)
with torch.no_grad():
    diffs=[]
    for h,w in [(64,64),(96,128)]:
        x=torch.randn(1,3,h,w)
        a=ref.forward_intermediates(x,indices=[5,8,11],norm=True,intermediates_only=True)
        b=ours.forward_intermediates(x,indices=(5,8,11))
        diffs.append({'hw':[h,w],'max_abs':[float((u-v).abs().max()) for u,v in zip(a,b)]})
result['dinov3_random_weight_equivalence']={'timm_version':timm.__version__,'cases':diffs,'pretrained_weight_test':False}
# Set proposal delta to +1, gate to .5; actual output is .5 * sigmoid(logit).
model=OverLoCKDinoCorrector(encoder_name='dummy_overlock',use_dino=False).eval()
with torch.no_grad():
    model.proposal_head[-1].weight.zero_()
    model.proposal_head[-1].bias.copy_(torch.tensor([10.,0.]))
    initial=torch.zeros(1,1,64,64)
    out=model(torch.rand(1,3,64,64),initial)
    result['candidate_logit_mismatch']={
      'candidate':float(out['candidate'][0,0,32,32]),
      'sigmoid_candidate_logit':float(out['candidate_logit'][0,0,32,32].sigmoid()),
      'actual_hard_foreground':bool(out['candidate'][0,0,32,32]>=.5),
      'logit_hard_foreground':bool(out['candidate_logit'][0,0,32,32]>=0)}
# Reproduce actual main --eval-only --checkpoint using a minimal encoder stub.
class Tiny(nn.Module):
    def __init__(self,**kw):
        super().__init__(); self.p=nn.Parameter(torch.tensor(0.)); self.dino_adapter=None
class StopProbe(Exception): pass
with tempfile.TemporaryDirectory(dir=ROOT/'纠错/分析/双线深审_20261204/audit') as tmp:
    task=Path(tmp); run=task/'runs/probe';run.mkdir(parents=True)
    cfg=ROOT/'纠错/代码/overlock_dino_correction/configs/e1_overlock_dino.json'
    requested=task/'requested.pt'
    torch.save({'model':{'p':torch.tensor(1.)}},requested)
    torch.save({'model':{'p':torch.tensor(2.)}},run/'best.pt')
    captured={}
    def build(*a,**kw):
        captured['actual_loaded_weight']=float(active.p)
        raise StopProbe()
    def build_model(**kw):
        global active
        active=Tiny(); return active
    train.OverLoCKDinoCorrector=build_model
    train.configure_runtime=lambda x:task
    train.prepare_partition=lambda *a,**kw:(None,{'calibration_groups':[],'audit_groups':[]})
    train._build_val_loader=build
    sys.argv=['probe','--work-root',str(task),'--cache',str(task),'--config',str(cfg),'--run-name','probe','--checkpoint',str(requested),'--eval-only']
    try:train.main()
    except StopProbe:pass
    captured['requested_weight']=1.
    captured['existing_best_weight']=2.
    result['eval_only_checkpoint_override']=captured
# Distance field separable pooling matches current implementation exactly for binary masks.
m=torch.zeros(2,1,80,96);m[0,0,16:24,17:39]=1;m[1,0,50:74,20:60]=1
fg=(m>=.5).float(); acc=torch.zeros_like(fg)
for r in (1,2,4,6,9,13,19,32):
    dil=torch.nn.functional.max_pool2d(fg,(2*r+1,1),stride=1,padding=(r,0))
    dil=torch.nn.functional.max_pool2d(dil,(1,2*r+1),stride=1,padding=(0,r))
    acc+=1-dil
sep=acc/8*(1-fg)
result['separable_distance_max_abs']=float((compute_prior_distance_field(m)-sep).abs().max())
print(json.dumps(result,ensure_ascii=False,indent=2))
(ROOT/'纠错/分析/双线深审_20261204/accuracy_probe_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
