"""Estimate the joint effect of a set of edits relative to the last real observation."""
import torch
from torch import nn
import torch.nn.functional as F
from impulse import OFFSET, STRIDE
from reduced_proxy import ResidualBlock
from reduced_texture import highpass


def delta_features(q0, corr0, y, x, error0, q, corr, maps, std):
    """The last measured error and TCA state serve as a fixed reference."""
    move = q-q0
    dc = .5*(corr.tanh()-corr0.tanh())
    rough = (maps.diff(dim=1).square().sum((1,2)) +
             maps.diff(dim=2).square().sum((1,2))) / (maps.square().sum((1,2))+1.e-6)
    rough = rough[None, :, None, None]
    latent = [move, dc, move*q0.ne(0), move*q.ne(0), move.square()*(y-q0),
              dc*(q0.ne(0)|q.ne(0)), move*(rough < .4), move*(rough >= 1.2)]
    v = list(F.conv_transpose2d(torch.cat(latent), maps[:,None],
                                stride=STRIDE, padding=OFFSET).chunk(len(latent)))
    power = F.conv_transpose2d(move.square(), torch.stack([maps, std], 1).square(),
                                stride=STRIDE, padding=OFFSET).clamp_min(0).sqrt()
    anchor = (x+error0)[:,None]
    hp = [highpass(anchor,k) for k in (3,7,15)]
    return torch.cat([*v,power,error0[:,None],*hp,(anchor-128)/32,
                      F.avg_pool2d(hp[0].abs(),7,1,3)],1)


class Delta(nn.Module):
    """The output is a change relative to a supplied measurement, in luma units."""
    def __init__(self, width=32):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(16,width,3,padding=1),
                                  *[ResidualBlock(width) for _ in range(4)],
                                  nn.SiLU(), nn.Conv2d(width,2,3,padding=1))
        self.register_buffer('scale', torch.tensor(
            [1.,.5,1.,1.,.3,.5,1.,1.,1.,.5,3.,3.,5.,6.,1.,3.])[None,:,None,None])

    def forward(self,v):
        z = self.body((v/self.scale).asinh()).float()
        radius = v[:,8:9] + v[:,9:10] + v[:,1:2].abs() + .015
        return v[:,:1] + z[:,:1]*radius, F.softplus(z[:,1:2]-3.)*radius.square()

    def estimate(self, anchor, scene, x, q, corr, templates):
        q0,corr0,error0 = anchor
        v = delta_features(q0,corr0,scene.state.y,x,error0,q,corr,*templates[:2])
        diff,var = self(v)
        estimate = (x+error0+diff[:,0]).clamp(0,255)-x
        return estimate, var[:,0]


def load_delta(path,device):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint.get('kind')!='delta':
        raise ValueError('Expected a joint change estimator')
    model = Delta()
    model.load_state_dict(checkpoint['state'])
    return model.to(device).eval().requires_grad_(False).estimate
