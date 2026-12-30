"""Estimate quantization error with per-symbol gains before projection into image space."""
import torch
from torch import nn
import torch.nn.functional as F
from impulse import OFFSET, STRIDE
from reduced_proxy import ResidualBlock
from reduced_texture import highpass
from search import luma


def signal(x, core, box):
    return torch.cat([highpass(x,k) for k in (3,7,15)] + [(x-128)/32,core,box],1)


def symbols(y, q, mu, sigma, corr):
    # Five quantities at each latent site. No synthesized images are inputs.
    return torch.stack([q-y,.5*corr.tanh(),q,mu,sigma],-1)


class LatentProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = nn.Parameter(torch.randn(1,320,1,1,8)*.1)
        self.mixer = nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,32),
                                   nn.SiLU(),nn.Linear(32,4))
        self.body = nn.Sequential(nn.Conv2d(14,48,3,padding=1),
                                  *[ResidualBlock(48) for _ in range(5)],
                                  nn.SiLU(),nn.Conv2d(48,1,3,padding=1))

    def forward(self, context, state, maps):
        d,c,q,mu,sigma = state.unbind(-1)
        active = q.ne(0)
        detail = q-mu
        v = torch.stack([3*d,4*c,q.asinh(),detail.asinh(),active.float(),sigma.asinh(),
                         (detail/(sigma.abs()+.15)).asinh(),q.sign()*d],-1)
        features = torch.cat([v,self.channel.expand(*v.shape[:-1],-1)],-1)
        z = self.mixer(features).float()
        # Four learned signed error terms vanish for zero quantization and
        # correction. The original fixed projections are available separately.
        latent = [d,c,d*active,c*active,d*z[...,0],c*z[...,1],
                  (d+c)*z[...,2],(d.abs()+c.abs())*z[...,3]]
        extra = (d.shape[-1]*STRIDE-context.shape[-1])//2
        flat = torch.cat(latent).flatten(2)
        # Explicit overlap-add avoids the large backward workspace some
        # convolution backends allocate for a 64x64 kernel with stride 16.
        columns = (maps.flatten(1).T @ flat).float()
        projections = F.fold(columns,context.shape[-2:],maps.shape[-2:],
                             stride=STRIDE,padding=OFFSET+extra)
        v = torch.cat([*projections.chunk(len(latent)), context],1)
        return 3*self.body((v/3).asinh())

    def estimate(self,scene,maps):
        s = scene.state
        context = signal(luma(s.image)[:,None],s.core,s.box)
        state = symbols(s.y,s.q,s.mu,s.sigma,scene.corr)
        return self(context,state,maps)[:,0]
