"""Amortize G32's training-only derivative using encoder-side latent features."""
import torch
from torch import nn
import torch.nn.functional as F
from aligned import AlignedPolicy


class Hint(nn.Module):
    """Small shared calibration of the gated latent projection.

    The image branch uses only local contrast from the original 8-bit source.
    Its output is an embedding on the latent grid, with 64 components per site.
    """
    def __init__(self):
        super().__init__()
        self.symbol=nn.Sequential(nn.Linear(5,12),nn.SiLU(),nn.Linear(12,1))
        self.texture=nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,1))
        self.gain=nn.Parameter(torch.ones(1,320,1,1))
        for layer in (self.symbol[-1],self.texture[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,inp,kernel,gate):
        q=inp.q
        offset=q-inp.y
        sigma=inp.sigma.clamp_min(.01)
        symbol=torch.stack((offset*2,q.asinh(),(q-inp.mu).asinh(),sigma.log(),
                            (inp.y-inp.mu).asinh()),-1)
        v=(offset+.1*self.symbol(symbol).squeeze(-1))*self.gain
        h=F.conv2d(v,kernel,padding=2)
        x=inp.image.mean(1,keepdim=True)*255.
        def token(z):
            return F.pixel_unshuffle(F.avg_pool2d(z,2),8)
        def contrast(d):
            return token(x-F.avg_pool2d(x,d,1,d//2,count_include_pad=False))
        source=torch.stack((h/3,(token(x)-128)/64,(contrast(3)/3).asinh(),
                            (contrast(5)/6).asinh(),(contrast(9)/10).asinh(),
                            (contrast(15)/12).asinh()),-1)
        calibrated=h+self.texture(source).squeeze(-1)
        return F.conv_transpose2d(gate*calibrated,kernel,padding=2)


class GuidedPolicy(AlignedPolicy):
    def __init__(self,width=24):
        super().__init__(width)
        self.hint=Hint().requires_grad_(False)

    def initial_embedding(self,inp,gate):
        return self.hint(inp,self.kernel,gate)
