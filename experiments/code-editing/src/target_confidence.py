"""Training frequencies for ambiguous pixels of a predicted infrared target.

The bin is fixed once from the *original* L reconstruction. A later edit
must not be able to change the spatial weights it is evaluated under.
"""
import torch
from torch.nn import functional as F


# Counts from the 583 fit images. Axes: core membership, local occupancy,
# absolute L error, and (background, target). See ops/count_confidence.py.
COUNTS = [
    [[[11657,999],[7487,397],[4074,93],[404,1]],
     [[1039,310],[699,153],[405,34],[40,0]],
     [[60,37],[43,11],[54,3],[8,0]],
     [[4,1],[3,0],[3,0],[1,0]]],
    [[[70,231],[40,103],[26,23],[3,0]],
     [[926,3458],[479,1394],[140,277],[9,1]],
     [[627,6063],[309,2256],[117,377],[5,4]],
     [[124,6505],[70,2105],[47,375],[3,7]]],
]


def frequencies(counts):
    # Smooth sparse cells with eight observations at the mean prevalence
    # conditional on core membership and the error bin.
    total = counts.sum(-1)
    prior = counts[...,1].sum(1,keepdim=True)/total.sum(1,keepdim=True)
    return (counts[...,1]+8*prior)/(total+8)


class SpatialWeights:
    def __init__(self, mode):
        if mode not in ('inner','posterior','blend'):
            raise ValueError('Unknown spatial weighting')
        self.mode = mode
        self.value = None

    @torch.no_grad()
    def __call__(self, masks, error):
        if self.value is not None:
            return self.value
        assert len(masks)==1 and error.shape==masks[:,0].shape
        core,halo,box,global_mask = masks.unbind(1)
        if self.mode=='inner':
            # Uniform near-target emphasis, with less influence from the ring.
            inside = core
            ring = (halo-core)*.2
        else:
            n = F.avg_pool2d(core[:,None],3,1,1,divisor_override=1)[:,0]
            group = (n>=4).long()+(n>=6).long()+(n>=8).long()
            a = error.abs()
            band = (a>=2).long()+(a>=4).long()+(a>=8).long()
            table = frequencies(error.new_tensor(COUNTS))
            prob = table[core.long(),group,band]
            inside = core*prob
            ring = (halo-core)*(prob/.18).clamp_max(1.)
        # The downstream actor forms .8*core + .18*halo + .02*box.
        weights = torch.stack([inside,inside+ring,.1*box,global_mask],1)
        self.value = (.5*(masks+weights) if self.mode=='blend' else weights)
        return self.value
