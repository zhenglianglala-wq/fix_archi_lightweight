"""C0 preserves the workstation CRM implementation. All variants start from scratch."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _pad32(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph == 0 and pw == 0:
        return x, (h, w)
    return F.pad(x, (0, pw, 0, ph), mode='reflect'), (h, w)


def _unpad(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    return x[..., : hw[0], : hw[1]]


def _gn(c: int) -> nn.GroupNorm:
    g = min(8, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


def _sobel_grad_l1(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dy_p = prob[:, :, 1:, :] - prob[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_p = prob[:, :, :, 1:] - prob[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    vy = mask[:, :, 1:, :]
    vx = mask[:, :, :, 1:]
    ly = ((dy_p - dy_t).abs() * vy).sum() / vy.sum().clamp_min(1.0)
    lx = ((dx_p - dx_t).abs() * vx).sum() / vx.sum().clamp_min(1.0)
    return 0.5 * (ly + lx)


def _bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    m = (valid > 0.5).float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
    loss_bce = (bce * m).sum() / m.sum().clamp_min(1.0)
    prob = torch.sigmoid(logits.float()) * m
    tgt = target.float() * m
    inter = (prob * tgt).sum(dim=(1, 2, 3))
    denom = (prob + tgt).sum(dim=(1, 2, 3)).clamp_min(1.0)
    loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return loss_bce + loss_dice


class _ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.down = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.down(x), inplace=True)


class CRMCorrector(nn.Module):
    """CRM (CVPR 2022): Continuous Alignment Module (CAM) + 隐式连续坐标 MLP 纠错网络。"""

    def __init__(self, fpn_dim=128, *, grid="legacy", correlation=False, discovery=False, feedback=False):
        super().__init__()
        # 轻量 4 阶段编码器（4ch 输入 [RGB, coarse]，严格控制在 ~9.3M 同量级）
        self.stem = nn.Sequential(
            nn.Conv2d(4, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(_ResBlock(48, 64, stride=2), _ResBlock(64, 64))
        self.layer2 = nn.Sequential(_ResBlock(64, 128, stride=2), _ResBlock(128, 128))
        self.layer3 = nn.Sequential(_ResBlock(128, 256, stride=2), _ResBlock(256, 256))
        self.layer4 = nn.Sequential(_ResBlock(256, 384, stride=2), _ResBlock(384, 384))

        self.lat4 = nn.Conv2d(384, fpn_dim, 1)
        self.lat3 = nn.Conv2d(256, fpn_dim, 1)
        self.lat2 = nn.Conv2d(128, fpn_dim, 1)
        self.lat1 = nn.Conv2d(64, fpn_dim, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(fpn_dim * 4, fpn_dim, 3, padding=1, bias=False),
            _gn(fpn_dim),
            nn.ReLU(inplace=True),
        )

        # Continuous Alignment Module (CAM): 预测相对连续坐标偏移 (dx, dy) + 连续隐式 MLP
        self.offset_head = nn.Sequential(
            nn.Conv2d(fpn_dim + 4, 64, 3, padding=1, bias=False),
            _gn(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1),
        )
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)

        # 隐式连续坐标 MLP（输入：对齐多尺度特征 + 连续偏移 dx,dy + 高分 RGB & coarse）
        self.implicit_mlp = nn.Sequential(
            nn.Conv2d(fpn_dim + 2 + 48 + 4, 128, 1, bias=False),
            _gn(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 1, bias=False),
            _gn(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )
        self.aux_s4 = nn.Conv2d(fpn_dim, 1, 1)
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

        if grid not in ("legacy","zero","center"):
            raise ValueError(grid)
        self.grid = grid
        if grid == "zero":
            self.offset_head = None
        self.local = Correlation(fpn_dim) if correlation else None
        self.discovery = Discovery(fpn_dim) if discovery else None
        self.feedback = nn.Conv2d(3, fpn_dim, 1) if feedback else None
        if feedback:
            nn.init.zeros_(self.feedback.weight)
            nn.init.zeros_(self.feedback.bias)

    def _forward_all(self, rgb, prior):
        rgb_p, hw = _pad32(rgb)
        pri_p, _ = _pad32(prior)
        norm_rgb = (rgb_p - self.rgb_mean) / self.rgb_std
        x_in = torch.cat([norm_rgb, pri_p], dim=1)

        f0 = self.stem(x_in)  # s2
        f1 = self.layer1(f0)  # s4
        f2 = self.layer2(f1)  # s8
        f3 = self.layer3(f2)  # s16
        f4 = self.layer4(f3)  # s32

        p4 = self.lat4(f4)
        p3 = self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        p1 = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode='bilinear', align_corners=False)

        h4, w4 = p1.shape[-2:]
        fpn = self.smooth(
            torch.cat(
                [
                    p1,
                    F.interpolate(p2, size=(h4, w4), mode='bilinear', align_corners=False),
                    F.interpolate(p3, size=(h4, w4), mode='bilinear', align_corners=False),
                    F.interpolate(p4, size=(h4, w4), mode='bilinear', align_corners=False),
                ],
                dim=1,
            )
        )
        flow = birth = None
        if self.local is not None:
            residual, flow = self.local(norm_rgb, pri_p)
            fpn = fpn + residual.to(fpn.dtype)
        if self.discovery is not None:
            residual, birth = self.discovery(norm_rgb, pri_p)
            fpn = fpn + residual.to(fpn.dtype)
        logits_s4 = self.aux_s4(fpn)

        # CAM 连续坐标对齐（在 s4 上预测连续偏移，经双线性 grid_sample 连续对齐到原图坐标）
        x_s4 = F.interpolate(x_in, size=(h4, w4), mode='bilinear', align_corners=False)
        delta_xy = (torch.tanh(self.offset_head(torch.cat([fpn, x_s4], dim=1))) * 0.05
                    if self.offset_head is not None else x_s4.new_zeros((fpn.size(0),2,h4,w4)))
        H, W = rgb_p.shape[-2:]
        delta_full = F.interpolate(delta_xy.float(), size=(H, W), mode='bilinear', align_corners=False)
        yy,xx = coordinates(H,W,rgb.device,self.grid=="center")
        gy,gx = torch.meshgrid(yy,xx,indexing='ij')
        grid = torch.stack([gx + delta_full[:,0], gy + delta_full[:,1]],dim=-1).clamp(-1.,1.)
        f0_up = F.interpolate(f0, size=(H,W),mode='bilinear',align_corners=False)

        def decode(features, detail, sample_grid, offset, original):
            aligned = F.grid_sample(features.float(),sample_grid,mode="bilinear",
                                    padding_mode="border",align_corners=False)
            return self.implicit_mlp(torch.cat([aligned,offset,detail,original],dim=1))

        def run(features):
            if self.feedback is not None and self.training:
                from torch.utils.checkpoint import checkpoint
                return checkpoint(decode,features,f0_up,grid,delta_full,x_in,use_reentrant=False)
            return decode(features,f0_up,grid,delta_full,x_in)

        first = run(fpn)
        final = first
        if self.feedback is not None:
            coarse = torch.sigmoid(logits_s4.detach().float())
            fine = F.avg_pool2d(torch.sigmoid(first.detach().float()),4,4)
            feedback = torch.cat([coarse,fine,F.avg_pool2d(pri_p,4,4)],1)
            final = run(fpn+self.feedback(feedback))
        aux = F.interpolate(logits_s4,size=(H,W),mode='bilinear',align_corners=False)
        return _unpad(final,hw),_unpad(aux,hw),_unpad(first,hw),flow,birth

    def compute_loss(self, rgb, prior, target, valid, shift_target=None):
        full, aux, first, flow, birth = self._forward_all(rgb,prior)
        m = (valid>0.5).float()
        prob = torch.sigmoid(full.float())
        loss_l1 = ((prob-target.float()).abs()*m).sum()/m.sum().clamp_min(1.)
        loss = (_bce_dice_loss(full,target,valid) + 0.4*_bce_dice_loss(aux,target,valid)
                + 0.5*loss_l1 + 2.*_sobel_grad_l1(prob,target.float(),m))
        if self.feedback is not None:
            loss = loss + 0.4*_bce_dice_loss(first,target,valid)
        if flow is not None:
            supervised = m[...,2::4,2::4] * target[...,2::4,2::4]
            active = shift_target[:,2:]
            w = supervised*(1.+3.*active)
            xy = F.smooth_l1_loss(flow[:,:2]/16.,shift_target[:,:2]/16., reduction='none').mean(1,keepdim=True)
            gate = F.binary_cross_entropy_with_logits(flow[:,2:],active,reduction='none')
            loss = loss + ((0.4*xy + 0.08*gate)*w).sum()/w.sum().clamp_min(1.)
        if birth is not None:
            # Supervise RGB-only proposals everywhere, emphasizing omitted foreground.
            blank = 1.-F.max_pool2d(prior,17,stride=1,padding=8)
            proposal = F.interpolate(birth.float(),size=target.shape[-2:],mode='bilinear',align_corners=False)
            bce = F.binary_cross_entropy_with_logits(proposal,target,reduction='none')
            w = m*(1.+3.*blank*target)
            loss = loss + .25*(w*bce).sum()/w.sum().clamp_min(1.)
        return loss

    @torch.no_grad()
    def predict_prob(self,rgb,prior):
        return self._forward_all(rgb,prior)[0].float().sigmoid()


def coordinates(h,w,device,center):
    def axis(n):
        if center:
            return (torch.arange(n,device=device,dtype=torch.float32)+.5)*2./n-1.
        return torch.linspace(-1.,1.,n,device=device,dtype=torch.float32)
    return axis(h),axis(w)


class Correlation(nn.Module):
    """Match image and mask embeddings over a +/-16 px window at stride four."""
    def __init__(self,dim):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(3,16,5,2,2),_gn(16),nn.SiLU(),nn.Conv2d(16,8,3,2,1))
        self.mask = nn.Sequential(nn.Conv2d(1,8,5,2,2),nn.SiLU(),nn.Conv2d(8,8,3,2,1))
        self.flow = nn.Sequential(nn.Conv2d(81+16,32,3,padding=1),_gn(32),nn.SiLU(),nn.Conv2d(32,3,1))
        self.inject = nn.Conv2d(4,dim,1)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    def forward(self,rgb,prior):
        a = F.normalize(self.image(rgb).float(),dim=1,eps=1e-5)
        b = F.normalize(self.mask(prior).float(),dim=1,eps=1e-5)
        n,c,h,w = a.shape
        patches = F.unfold(b,9,padding=4).view(n,c,81,h,w)
        corr = (a[:,:,None]*patches).sum(1)
        result = self.flow(torch.cat([a,b,corr],1)).float()
        xy = result[:,:2].tanh()*16.
        y,x = coordinates(h,w,prior.device,True)
        gy,gx = torch.meshgrid(y,x,indexing="ij")
        grid = torch.stack([gx+xy[:,0]/(2*w),gy+xy[:,1]/(2*h)],dim=-1)
        base = F.avg_pool2d(prior.float(),4,4)
        moved = F.grid_sample(base,grid,align_corners=False)
        gate = result[:,2:].sigmoid()
        features = torch.cat([gate*(moved-base),gate*xy/16.,gate],1)
        return self.inject(features),torch.cat([xy,result[:,2:]],1)


class Discovery(nn.Module):
    """Independent image-only proposal, then fuse with observed foreground context."""
    def __init__(self,dim):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(3,32,5,2,2),_gn(32),nn.SiLU(),
                   nn.Conv2d(32,48,3,2,1),_gn(48),nn.SiLU(),
                   nn.Conv2d(48,48,3,padding=2,dilation=2),_gn(48),nn.SiLU(),
                   nn.Conv2d(48,48,3,padding=4,dilation=4),_gn(48),nn.SiLU())
        self.proposal = nn.Conv2d(48,1,1)
        self.fuse = nn.Sequential(nn.Conv2d(50,48,3,padding=1),_gn(48),nn.SiLU(),nn.Conv2d(48,dim,1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self,rgb,prior):
        f = self.image(rgb)
        logits = self.proposal(f)
        return self.fuse(torch.cat([f,logits.sigmoid(),F.avg_pool2d(prior,4,4)],1)),logits
