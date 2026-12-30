"""Predict errors before and after rounding, supervised by offline measurements.

The frozen routines at inference need no codec model. The new basis only
projects perturbations. The auxiliary head is trained on continuous-latent
bias and never receives a synthesized feature or an image from the decoder.
"""
import torch
from torch import nn
from torch.nn import functional as F

from impulse import STRIDE
from reduced_latent import LatentProxy, signal, symbols
from reduced_proxy import ResidualBlock
from reduced_texture import highpass
from search import luma


def tower(channels,width,layers):
    return nn.Sequential(nn.Conv2d(channels,width,3,padding=1),
                         *[ResidualBlock(width) for _ in range(layers)],
                         nn.SiLU(),nn.Conv2d(width,1,3,padding=1))


def overlap(latents,kernels,side,edge):
    # A site is centered within its 16x16 pixel block. Image crops are always
    # aligned to that grid and include a halo of extra quantized sites.
    extra = (latents.size(-1)*STRIDE-side)//2
    padding = (edge-STRIDE)//2+extra
    assert padding>=0 and (edge-STRIDE)%2==0
    B,groups = latents.shape[:2]
    values = latents.flatten(0,1).flatten(2)
    columns = (kernels@values).float()
    return F.fold(columns,(side,side),(edge,edge),stride=STRIDE,padding=padding).view(B,groups,side,side)


class SplitProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = LatentProxy().requires_grad_(False)
        self.bias_head = tower(12,32,4)
        # A low-rank, local correction to mean impulse maps. All four input
        # fields vanish with the rounding and TCA corrections.
        self.project = nn.Conv2d(320*4,4*48,1,bias=False)
        self.kernel = nn.Parameter(torch.randn(32*32,48)*.05)
        self.residual_head = tower(24,48,5)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def fields(self,context,state,maps):
        side = context.shape[-1]
        d,c,q,_,_ = state.unbind(-1)
        y = q-d
        estimate = self.anchor(context,state,maps).float()
        dc = maps.sum((1,2)).abs()
        contrast = torch.where((dc==dc.max())[None,:,None,None],highpass(y,3),y)
        detail = q.ne(0)
        # Unquantized contrast, local structure of the source and detector.
        raw = torch.stack([contrast,contrast.tanh(),d,c,d*detail,c*detail],1)
        proj = overlap(raw,maps.flatten(1).T,side,maps.size(-1))
        fine = [highpass(proj[:,:1],k) for k in (3,7,15)]
        continuous = torch.cat([context,*fine,
                                *[f-context[:,i:i+1] for i,f in enumerate(fine)]],1)
        bias = 3*self.bias_head((continuous/3).asinh()).float()
        local = self.project(torch.cat([d,c,d*detail,c*detail],1))
        local = overlap(local.unflatten(1,(4,48)),self.kernel,side,32)
        quant = proj[:,2:3]+proj[:,3:4]
        x = torch.cat([proj[:,1:],local,context,*fine,estimate,bias,quant,estimate-bias,
                       estimate-bias-quant,highpass(estimate,3)],1)
        assert x.shape[1]==24
        refined = estimate+2*self.residual_head((x/3).asinh()).float()
        return refined,bias

    def forward(self,context,state,maps):
        return self.fields(context,state,maps)[0]

    def estimate(self,scene,maps):
        s = scene.state
        context = signal(luma(s.image)[:,None],s.core,s.box)
        state = symbols(s.y,s.q,s.mu,s.sigma,scene.corr)
        return self(context,state,maps)[:,0]


def load_split(data,device):
    if data.get('kind')!='split':
        raise ValueError('Invalid split residual estimator')
    net = SplitProxy()
    net.load_state_dict(data['state'])
    net.to(device).eval().requires_grad_(False)
    return net.estimate
