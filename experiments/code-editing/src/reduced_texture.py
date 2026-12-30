"""Predict initial signed errors from detail contrasts and rounding state."""
import torch
from torch import nn
import torch.nn.functional as F

from impulse import OFFSET, STRIDE
from reduced_proxy import ResidualBlock
from search import luma


def highpass(x, width):
    return x - F.avg_pool2d(x, width, 1, width//2, count_include_pad=False)


def texture_features(image, core, box, y, q, corr, maps):
    """Exclude the dominant DC channel from all retained texture bands."""
    d = q-y
    c = .5*corr.tanh()
    nonzero = q.ne(0)
    ac = maps.sum((1, 2)).abs()
    dc = ac.eq(ac.max())[None, :, None, None]
    rough = (maps.diff(dim=1).square().sum((1,2)) +
             maps.diff(dim=2).square().sum((1,2))) / (maps.square().sum((1,2))+1.e-6)
    rough = rough[None, :, None, None]
    detail = q.masked_fill(dc, 0)
    latent = [d, c, d*nonzero, c*nonzero, detail*(rough < .4),
              detail*((rough >= .4) & (rough < 1.2)), detail*(rough >= 1.2),
              detail.sign(), highpass(q, 3)*dc, (d+c)*(rough >= 1.2)]
    feat = F.conv_transpose2d(torch.cat(latent), maps[:, None],
                              stride=STRIDE, padding=OFFSET).chunk(len(latent))
    x = luma(image)[:, None]
    texture = feat[4]+feat[5]+feat[6]
    v = [*feat, *[highpass(x, k) for k in (3, 7, 15, 31)],
         *[highpass(texture, k) for k in (3, 7, 15)],
         *[highpass(texture-x, k) for k in (3, 7, 15)],
         (x-128)/32, F.avg_pool2d(highpass(x,3).abs(), 7, 1, 3),
         core.float(), box.float()]
    return torch.cat(v, 1)


class Texture(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(24, width, 3, padding=1),
                                  *[ResidualBlock(width) for _ in range(5)],
                                  nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, v):
        return 3*self.body((v/3).asinh())

    def estimate(self, scene, maps):
        s = scene.state
        v = texture_features(s.image, s.core, s.box, s.y, s.q, scene.corr, maps)
        return self(v)[:, 0]
