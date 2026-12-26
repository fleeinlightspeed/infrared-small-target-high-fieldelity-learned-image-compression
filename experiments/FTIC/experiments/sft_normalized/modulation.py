"""Multi-resolution conditional transforms. Synthesis only accepts decoded latents."""
import torch
from torch import nn
from torch.nn import functional as F
from types import MethodType
from models.flic import ste_round

WIDTH=16
def condition(c,stride=1):
    return nn.Sequential(nn.Conv2d(c,WIDTH,3,stride,1),nn.LeakyReLU(.1))

class Affine(nn.Module):
    def __init__(self,ch,inputs):
        super().__init__()
        self.hidden=condition(inputs)
        self.last=nn.Conv2d(WIDTH,2*ch,1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
    def forward(self,x,c):
        a,b=self.last(self.hidden(c)).chunk(2,1)
        return x*(1+a)+b

class Modulation(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.pyramid=nn.ModuleList(condition(c,2) for c in [4,WIDTH,WIDTH,WIDTH])
        self.enc=nn.ModuleList(Affine(c,WIDTH+1) for c in [96,144,256,320])
        if g in 'EF':
            self.z_proj=nn.Conv2d(192,WIDTH,1)
            self.y_proj=nn.Conv2d(320,WIDTH,1)
            self.dec=nn.ModuleList(Affine(c,WIDTH*2) for c in [320,256,144,96])
        if g=='F':
            self.hyper=nn.ModuleList(Affine(c,WIDTH+1) for c in [256,192])

def analyze(net,x,roi):
    if not hasattr(net,'sft'):
        y=net.g_a(x)
        return y,net.h_a(y)
    s=net.sft
    condition_map=torch.cat([x,roi],1)
    for i,layer in enumerate(net.g_a):
        x=layer(x)
        if i in (0,3,6,9):
            k=i//3
            condition_map=s.pyramid[k](condition_map)
            roi=F.max_pool2d(roi,2)
            c=torch.cat([condition_map,roi],1)
            x=s.enc[k](x,c)
    if not hasattr(s,'hyper'):
        return x,net.h_a(x)
    z=x
    for i,layer in enumerate(net.h_a):
        z=layer(z)
        if i in (0,3):
            z=s.hyper[i//3](z,F.adaptive_max_pool2d(c,z.shape[-2:]))
    return x,z

def synthesize(net,yhat,zhat):
    if not hasattr(net,'sft') or not hasattr(net.sft,'dec'):
        return net.g_s(yhat)
    s=net.sft
    cond=torch.cat([s.y_proj(yhat),F.interpolate(s.z_proj(zhat),size=yhat.shape[-2:],mode='bilinear',align_corners=False)],1)
    x=s.dec[0](yhat,cond)
    for i,layer in enumerate(net.g_s):
        x=layer(x)
        if i in (0,3,6):
            x=s.dec[1+i//3](x,F.interpolate(cond,size=x.shape[-2:],mode='bilinear',align_corners=False))
    return x

def forward(net,x,roi):
    y,z=analyze(net,x,roi)
    _,pz=net.entropy_bottleneck(z)
    offset=net.entropy_bottleneck._get_medians()
    zhat=ste_round(z-offset)+offset
    scales=net.h_scale_s(zhat)
    means=net.h_mean_s(zhat)
    q=ste_round(y)
    mu,sigma,lrp=net.tca(torch.cat([means,scales],1),q)
    _,py=net.gaussian_conditional(y,sigma,mu)
    rec=synthesize(net,q+.5*torch.tanh(lrp),zhat)
    return dict(x_hat=rec,likelihoods=dict(y=py,z=pz),para=dict(y=y,means=mu,scales=sigma))

def augment(net,g):
    assert g in ('C','D','E','F') and list(net.config)==[2]*6
    net.sft=Modulation(g)
    net.forward=MethodType(forward,net)
