"""Source-aligned quantization error estimator. No layer from the FTIC decoder.

The first predictor estimates luminance residuals from the rounding state.
The second stage correlates *source* detail and predicted error with the
channel impulse maps before it learns per-symbol corrections. The matched
inputs can be precomputed during training on the same 16-pixel grid.
"""
import torch
from torch import nn
import torch.nn.functional as F

from impulse import STRIDE,OFFSET,SIZE
from reduced_latent import LatentProxy,signal,symbols
from reduced_proxy import ResidualBlock
from reduced_texture import highpass
from search import luma


def matched(detail,maps):
    """Compute inner products with unit-energy templates at each latent site."""
    b,c,h,w=detail.shape
    assert h%STRIDE==w%STRIDE==0 and maps.shape==(320,SIZE,SIZE)
    basis=F.normalize(maps.flatten(1),dim=1,eps=1.e-6)
    patches=F.unfold(detail.flatten(0,1)[:,None],SIZE,padding=OFFSET,stride=STRIDE)
    return (basis@patches).reshape(b,c,320,h//STRIDE,w//STRIDE).permute(0,2,3,4,1)


def project(fields,maps,shape):
    """Overlap-add on the full latent grid or a haloed crop of it."""
    b,g,c,h,w=fields.shape
    y,x=shape
    extra=(h*STRIDE-y)//2,(w*STRIDE-x)//2
    if not all(t>=0 and t%STRIDE==0 for t in extra):
        raise ValueError('Unaligned latent context')
    columns=(maps.flatten(1).T@fields.flatten(0,1).flatten(2)).float()
    out=F.fold(columns,shape,SIZE,padding=(OFFSET+extra[0],OFFSET+extra[1]),stride=STRIDE)
    return out.reshape(b,g,y,x)


class MatchedProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor=LatentProxy().requires_grad_(False)
        self.token=nn.Parameter(torch.randn(1,320,1,1,8)*.05)
        self.channel=nn.Sequential(nn.Linear(24,40),nn.SiLU(),nn.Linear(40,32),
                                   nn.SiLU(),nn.Linear(32,6))
        # The 2x2 phase is retained explicitly, including in the training crops.
        self.correction=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(24*4,64,3,padding=1),
                                      *[ResidualBlock(64) for _ in range(4)],
                                      nn.SiLU(),nn.Conv2d(64,4,3,padding=1),nn.PixelShuffle(2))
        nn.init.zeros_(self.correction[-2].weight)
        nn.init.zeros_(self.correction[-2].bias)

    @torch.no_grad()
    def prepare(self,context,state,maps):
        prior=self.anchor(context,state,maps).float()
        fields=matched(torch.cat([context[:,:3],prior],1),maps)
        return torch.cat([context,prior],1),torch.cat([state,fields],-1)

    def forward(self,context,state,maps):
        d,c,q,mu,sd,a,b,h,e=state.unbind(-1)
        active=q.ne(0).float()
        detail=q-mu
        raw=torch.stack([3*d,4*c,q.asinh(),detail.asinh(),active,sd.asinh(),
                         (detail/(sd.abs()+.15)).asinh(),q.sign()*d,
                         (a/3).asinh(),(b/6).asinh(),(h/8).asinh(),(e/3).asinh(),
                         ((b-a)/4).asinh(),((h-b)/5).asinh(),(q.sign()*h/4).asinh(),
                         (d*e).asinh()],-1)
        f=torch.cat([raw,self.token.expand(*raw.shape[:-1],-1)],-1)
        z=self.channel(f).float()
        # Contributions disappear for sites without a quantization or TCA change.
        gate=d.abs()+c.abs()
        latents=torch.stack([d,c,d*active,c*active,
                             d*z[...,0],c*z[...,1],(d+c)*z[...,2],gate*z[...,3],
                             gate*active*z[...,4],gate*z[...,5]],1)
        fields=project(latents,maps,context.shape[-2:])
        prior=context[:,6:7]
        linear=fields[:,0:1]+fields[:,1:2]
        hp=[highpass(prior,k) for k in (3,7,15)]
        m3=F.avg_pool2d(prior.abs(),3,1,1,count_include_pad=False)
        mx=F.avg_pool2d(context[:,:1].abs(),5,1,2,count_include_pad=False)
        features=torch.cat([context,fields,*hp,linear,linear-prior,m3,mx],1)
        return prior+2*self.correction((features/3).asinh()).float()

    def estimate(self,scene,maps):
        s=scene.state
        context=signal(luma(s.image)[:,None],s.core,s.box)
        state=symbols(s.y,s.q,s.mu,s.sigma,scene.corr)
        pixels,tokens=self.prepare(context,state,maps)
        return self(pixels,tokens,maps)[:,0]


def load_match(data,device):
    if data.get('kind')!='matched':
        raise ValueError('Expected source-aligned residual weights')
    model=MatchedProxy()
    model.load_state_dict(data['state'])
    model.to(device).eval().requires_grad_(False)
    return model.estimate
