"""Postfilter from decoder luminance and optional decoded anchor corrections."""
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.filter=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.SiLU(),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x):
        return x+self.filter(x)

class Filter(nn.Module):
    def __init__(self,c=24):
        super().__init__()
        self.blocks=nn.Sequential(nn.Conv2d(20,c,3,padding=1),nn.SiLU(),Block(c),Block(c),Block(c),nn.Conv2d(c,4,3,padding=1))
        nn.init.zeros_(self.blocks[-1].weight);nn.init.zeros_(self.blocks[-1].bias)

    def forward(self,y,delta=None,marked=None):
        # y and residuals are float32 in digital luminance units.
        if delta is None:
            assert marked is None
            delta=marked=torch.zeros_like(y)
        assert y.shape==delta.shape==marked.shape and y.shape[1]==1
        smooth=lambda k:F.avg_pool2d(y,k,1,k//2,count_include_pad=False)
        features=torch.cat((y/127.5-1.,(y-smooth(3))/8.,(y-smooth(7))/8.,delta/6.,marked),1)
        residual=F.pixel_shuffle(self.blocks(F.pixel_unshuffle(features,2)),2)
        return (y+delta+4.*residual*(1.-marked)).clamp(0.,255.)

def load_filter(path,device):
    model=Filter()
    info=torch.load(path,map_location='cpu',weights_only=True)
    assert info['epoch']==100 and info['train_count']==663 and info['width']==24
    model.load_state_dict(info['model'],strict=True)
    return model.eval().requires_grad_(False).to(device)
