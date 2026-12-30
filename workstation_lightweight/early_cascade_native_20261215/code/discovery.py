"""X5 differs from X1 only by a second-pass image proposal with remote-region supervision."""
import torch
from torch import nn
from torch.nn import functional as F
from models_x import X1EarlyCascadeCRMHRNet, _gn


def block(inp, out, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(inp,out,3,stride,padding=dilation,dilation=dilation,bias=False),
                         _gn(out),nn.SiLU())


class RoofDiscovery(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # The roof logit is computed without the input annotation or cascade feedback.
        self.image=nn.Sequential(block(3,24,2),block(24,48,2),block(48,48))
        self.context=nn.Sequential(block(48,64,2),block(64,64,dilation=2),block(64,64,dilation=4))
        self.merge=block(112,48)
        self.roof=nn.Conv2d(48,1,1)
        self.verify=nn.Sequential(block(51,32),nn.Conv2d(32,channels,1))
        nn.init.zeros_(self.verify[-1].weight)
        nn.init.zeros_(self.verify[-1].bias)

    def forward(self,image,prior,feedback):
        local=self.image(image)
        context=F.interpolate(self.context(local),size=local.shape[-2:],mode='bilinear',align_corners=False)
        features=self.merge(torch.cat((local,context),1))
        logits=self.roof(features).float()
        far=1.-F.max_pool2d(prior.float(),17,1,8)
        mask=F.avg_pool2d(far,4,4)
        cues=torch.cat((features,logits.sigmoid(),mask,feedback.float()),1)
        # No hard object threshold. The unchanged first pass can still repair near edges.
        return self.verify(cues)*mask,logits


class X5Discovery(X1EarlyCascadeCRMHRNet):
    def __init__(self,pretrained_w32_file=None):
        super().__init__(pretrained_w32_file)
        self.discovery=RoofDiscovery(self.encoder.out_channels[0])

    def forward_step2(self,ctx,o1,return_3d=False):
        rgb,prior=ctx['norm_rgb'],ctx['pri_p']
        size=prior.shape[-2:]
        q4=o1['l4'].detach().sigmoid()
        q8=o1['l8'].detach().sigmoid()
        up=lambda q:F.interpolate(q,size=size,mode='bilinear',align_corners=False)
        x=torch.cat([rgb,prior,ctx['dist_p'],up(q8),up(q4)],1)
        feats=self.encoder(x)
        extra,logits=self.discovery(rgb,prior,q4)
        feats[0]=feats[0]+extra.to(feats[0].dtype)
        out=self.decoder(feats,self.s2_stem(x),x)
        out.update(hw=ctx['hw'],proposal=logits)
        if return_3d:
            out['aux_3d']=self.aux_3d_head(out['p4_feat'])
        return out


def discovery_loss(logits,prior,target,valid):
    # Supervise all roofs. Emphasize omitted far foreground and confident far false positives.
    far=1.-F.max_pool2d(prior.float(),17,1,8)
    score=F.interpolate(logits.float(),size=target.shape[-2:],mode='bilinear',align_corners=False)
    hard=(score.detach().sigmoid()>.35).float()*(1-target)
    weights=valid*(1.+far*(3.*target+hard))
    loss=F.binary_cross_entropy_with_logits(score,target,reduction='none')
    return .25*((weights*loss).flatten(1).sum(1)/weights.flatten(1).sum(1).clamp_min(1.)).mean()
