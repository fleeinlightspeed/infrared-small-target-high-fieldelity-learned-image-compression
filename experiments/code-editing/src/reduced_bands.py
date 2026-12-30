"""Group signed quantization residuals by spatial frequency before error prediction."""
import torch
from torch import nn
from torch.nn import functional as F
from impulse import OFFSET, STRIDE
from reduced_proxy import ResidualBlock
from search import luma


class Bands(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(24,48,3,padding=1),
            *[ResidualBlock(48) for _ in range(6)], nn.SiLU(), nn.Conv2d(48,1,3,padding=1))

    def forward(self,x):
        return 3*self.body((x/3).asinh())

    def estimate(self,scene,maps):
        s = scene.state
        v = band_features(s.image,s.core,s.box,s.y,s.q,scene.corr,maps)
        return self(v)[:,0]


def band_features(image,core,box,y,q,corr,maps):
    energy = maps.square().sum((1,2))
    variation = maps.diff(dim=1).square().sum((1,2))+maps.diff(dim=2).square().sum((1,2))
    order = (variation/(energy+1.e-6)).argsort(stable=True)
    x = luma(image)[:,None]
    d,c = q-y,.5*corr.tanh()
    groups = 8
    # Grouped transpose convolution keeps the same MAC count as two single projections.
    proj = F.conv_transpose2d(torch.cat((d,c))[:,order],maps[order,None],groups=groups,
                              stride=STRIDE,padding=OFFSET)
    a,b = proj.chunk(2)
    high = [x-F.avg_pool2d(x,k,1,k//2,count_include_pad=False) for k in (3,7,15)]
    return torch.cat([a,b,a.sum(1,keepdim=True),b.sum(1,keepdim=True),
                      *high,(x-128)/32,core.float(),box.float()],1)
