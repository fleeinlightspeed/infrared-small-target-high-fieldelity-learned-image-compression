"""Estimate the signed luminance error using source high-pass and latent residuals only."""
import torch
from torch import nn
import torch.nn.functional as F

from impulse import OFFSET, STRIDE
from search import luma


def features(image, core, box, y, q, corr, maps):
    x = luma(image)[:,None]
    high = [x-F.avg_pool2d(x, k, 1, k//2, count_include_pad=False) for k in (3,7,15)]
    d = q-y
    c = .5*corr.tanh()
    # All four projections are residuals. No latent is decoded here.
    deltas = torch.cat((d, c, d*(q!=0), c*(q!=0)))
    projected = F.conv_transpose2d(deltas,maps[:,None],stride=STRIDE,padding=OFFSET)
    return torch.cat([*projected.chunk(4),*high,(x-128)/32,core.float(),box.float()],1)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(width,width,3,padding=1), nn.SiLU(),
                                  nn.Conv2d(width,width,3,padding=1))
    def forward(self,x):
        return x+.25*self.conv(x)


class Proxy(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(10,width,3,padding=1),
                                  *[ResidualBlock(width) for _ in range(4)],
                                  nn.SiLU(),nn.Conv2d(width,1,3,padding=1))

    def forward(self,v):
        return 3*self.body((v/3).asinh())

    def estimate(self,scene,maps):
        s = scene.state
        v = features(s.image,s.core,s.box,s.y,s.q,scene.corr,maps)
        return self(v)[:,0]


def load_proxy(path,device):
    state = torch.load(path,map_location='cpu',weights_only=True)
    if state.get('kind') == 'matched':
        from reduced_match import load_match
        return load_match(state,device)
    if state.get('kind') == 'split':
        from reduced_split import load_split
        return load_split(state,device)
    if state.get('kind') == 'gain':
        from reduced_gain import load_gain
        return load_gain(state,device)
    if state.get('kind') == 'latent':
        from reduced_latent import LatentProxy
        model = LatentProxy()
        model.load_state_dict(state['state'])
        return model.to(device).eval().requires_grad_(False).estimate
    if state.get('kind') == 'texture':
        from reduced_texture import Texture
        model = Texture()
        model.load_state_dict(state['state'])
        return model.to(device).eval().requires_grad_(False).estimate
    if state.get('kind') == 'bands':
        from reduced_bands import Bands
        model = Bands()
        model.load_state_dict(state['state'])
        return model.to(device).eval().requires_grad_(False).estimate
    if 'kind' in state:
        kind,weight = state['kind'],state['weight'].to(device)
        if kind not in ('d','dc','joint'):
            raise ValueError('Unknown residual projection')
        def project(scene,maps):
            d = scene.state.q-scene.state.y
            c = .5*scene.corr.tanh()
            t = d if kind=='d' else d+c if kind=='dc' else torch.cat([d,c],1)
            return F.pixel_shuffle(F.conv2d(t,weight,padding=1),16)[:,0]
        return project
    model = Proxy()
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False).estimate
