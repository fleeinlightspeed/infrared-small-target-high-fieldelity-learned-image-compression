"""Calibrate error projections with local activity and retained contrast bands."""
import torch
import torch.nn as nn
from torch.nn import functional as F
from impulse import OFFSET, STRIDE
from reduced_latent import LatentProxy
from reduced_texture import highpass


class GainProxy(LatentProxy):
    """Warm-started residual model. Does not run the FTIC synthesis transform."""
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Conv2d(960,32,1),nn.SiLU(),nn.Conv2d(32,16,3,padding=1))
        self.mixer[0] = nn.Linear(32,32)
        self.mixer[-1] = nn.Linear(32,6)
        self.body[0] = nn.Conv2d(24,48,3,padding=1)

    @torch.no_grad()
    def initialize(self,previous):
        frozen = LatentProxy()
        frozen.load_state_dict(previous)
        self.channel.copy_(frozen.channel)
        self.mixer[0].weight[:,:16].copy_(frozen.mixer[0].weight)
        self.mixer[0].weight[:,16:].zero_()
        self.mixer[0].bias.copy_(frozen.mixer[0].bias)
        self.mixer[2].load_state_dict(frozen.mixer[2].state_dict())
        self.mixer[-1].weight[:4].copy_(frozen.mixer[-1].weight)
        self.mixer[-1].bias[:4].copy_(frozen.mixer[-1].bias)
        self.body[0].weight.zero_()
        self.body[0].weight[:,:8].copy_(frozen.body[0].weight[:,:8])
        self.body[0].weight[:,18:].copy_(frozen.body[0].weight[:,8:])
        self.body[0].bias.copy_(frozen.body[0].bias)
        for a,b in zip(self.body[1:],frozen.body[1:]):
            a.load_state_dict(b.state_dict())

    def forward(self,context,state,maps):
        d,c,q,mu,sigma = state.unbind(-1)
        active = q.ne(0)
        detail = q-mu
        v = torch.stack([3*d,4*c,q.asinh(),detail.asinh(),active.float(),sigma.asinh(),
                         (detail/(sigma.abs()+.15)).asinh(),q.sign()*d],-1)
        around = self.context(torch.cat([q.asinh(),(3*d).asinh(),sigma.asinh()],1))
        around = around.permute(0,2,3,1)[:,None]
        features = torch.cat([v,self.channel.expand(*v.shape[:-1],-1),
                              around.expand(*v.shape[:-1],-1)],-1)
        z = self.mixer(features).float()
        # Only local contrast is used for the dominant DC channel.
        dc = maps.sum((1,2)).abs()
        ac = torch.where((dc==dc.max())[None,:,None,None], highpass(q,3), q)
        latent = [d,c,d*active,c*active,d*z[...,0],c*z[...,1],
                  (d+c)*z[...,2],(d.abs()+c.abs())*z[...,3],
                  ac,ac.sign(),ac*z[...,4].tanh(),ac.sign()*z[...,5]]
        extra = (d.shape[-1]*STRIDE-context.shape[-1])//2
        flat = torch.cat(latent).flatten(2)
        columns = (maps.flatten(1).T@flat).float()
        v = list(F.fold(columns,context.shape[-2:],maps.shape[-2:],
                        stride=STRIDE,padding=OFFSET+extra).chunk(len(latent)))
        hp = [highpass(v[8],k) for k in (3,7,15)]
        contrast = [h-context[:,i:i+1] for i,h in enumerate(hp)]
        v = torch.cat([*v,*hp,*contrast,context],1)
        return 3*self.body((v/3).asinh())


def load_gain(data,device):
    factor = float(data.get('factor',1.))
    if data.get('kind')!='gain' or not .75<=factor<=1.25:
        raise ValueError('Invalid per-symbol calibration')
    model = GainProxy()
    model.load_state_dict(data['state'])
    model.to(device).eval().requires_grad_(False)
    def estimate(scene,maps):
        return factor*model.estimate(scene,maps)
    return estimate
