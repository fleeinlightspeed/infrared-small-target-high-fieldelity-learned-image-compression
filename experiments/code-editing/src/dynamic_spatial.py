"""Condition the signed template response on the current decoded patch.

This calibrator reuses the one original synthesis. No ground truth, candidate
synthesis, or decoder derivative is needed. Coordinates refer to image pixels.
"""
import torch
from torch import nn
from torch.nn import functional as F

from dynamic_geometry import local_templates
from impulse import SIZE, STRIDE, OFFSET
from template_world import TemplateWorld, distortion


def image_features(lum,support):
    """One small neighbourhood per pixel in the union of predicted regions."""
    pixel = support.pixel
    width = lum.shape[-1]
    flat = lum.flatten(1)
    center = flat.gather(1,pixel)
    base = [(center-128)/64,(support.error/3).asinh(),*support.mask.float().unbind(1)]
    for stride in (1,3):
        for r,c in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)):
            y = (pixel//width+stride*r).clamp(0,width-1)
            x = (pixel%width+stride*c).clamp(0,width-1)
            diff = flat.gather(1,y*width+x)-center
            base.append((diff/4).asinh())
    return torch.stack(base,-1)


def patches(support,actions,e,maps,side):
    """Finite differences in a 64x64 impulse. No input or decoder backward pass."""
    ids,sign = actions['ids'],actions['delta']
    pixel = support.pixel[:,None]
    cy = ids[:,:,None]//side%side
    cx = ids[:,:,None]%side
    iy = pixel//(side*STRIDE)-cy*STRIDE+OFFSET
    ix = pixel%(side*STRIDE)-cx*STRIDE+OFFSET
    channel = ids[:,:,None]//(side*side)
    values = [e.template,e.variance.sqrt()]
    for r,c in ((-1,0),(1,0),(0,-1),(0,1)):
        y,x = iy+r,ix+c
        keep = (y>=0)&(x>=0)&(y<SIZE)&(x<SIZE)
        index = (channel*SIZE+y)*SIZE+x
        k = maps.flatten()[index.masked_fill(~keep,0)]
        values.append((k*keep)*sign[...,None]-e.template)
    return (torch.stack(values,-1)*2).asinh()


class SpatialWorld(TemplateWorld):
    """The original rate and whole-image heads with one spatial correction head."""
    def __init__(self,width=24):
        super().__init__()
        self.action = nn.Linear(32,width)
        self.point = nn.Linear(21,width,bias=False)
        self.kernel = nn.Linear(6,width,bias=False)
        self.mixer = nn.Sequential(nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        nn.init.zeros_(self.mixer[-1].weight)
        nn.init.zeros_(self.mixer[-1].bias)

    def forward(self,support,actions,e,features,local):
        original,noise,energy,full,rate = super().forward(support,actions,e)
        z = self.action(self.features(actions,e))[:,:,None]+self.point(features)[:,None]
        mixed = self.mixer(z+self.kernel(local)).squeeze(-1)
        # Vanishes identically for a masked, zero-amplitude or out-of-range impulse.
        radius = (e.template.square()+e.variance).sqrt()
        response = original+radius*mixed.tanh()*1.5
        return response,noise,energy,full,rate


def load_spatial(impulses,weights,device):
    raw = torch.load(impulses,map_location=device,weights_only=True)
    state = torch.load(weights,map_location=device,weights_only=True)
    model = SpatialWorld(state['action.weight'].shape[0]).to(device)
    model.load_state_dict(state)
    return raw['mean'],raw['std'],model.requires_grad_(False).eval()


def predict(support,actions,header,templates,side,lum):
    maps,std,model = templates
    e,embedded = local_templates(support,actions,header,maps,std,side)
    features = image_features(lum,support)
    local = patches(support,actions,e,maps,side)
    return distortion(support,model(support,embedded,e,features,local))
