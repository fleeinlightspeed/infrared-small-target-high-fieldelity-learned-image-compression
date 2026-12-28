"""A dense latent policy with an ROI-gated convolution and a tied projection.

The frozen 5x5 filters use channel embeddings pooled from the existing G32
calibration. No runtime candidates, rendering, search or image residual input.
"""
from typing import NamedTuple
import torch
from torch import nn,Tensor
import torch.nn.functional as F
from markov import JointPolicy, Prediction, rate_features, MAX_EDITS, CHANNELS
from policy import regions


def pooled_filters(maps):
    """Fold the stride-16 offsets into a latent 5x5 kernel with 64 features.

    A 64x64 impulse has origin -24. Padding 8 gives offsets -32..47.
    Pool each 2x2 subcell with L2-normalized all-ones weights. The convolution
    is cross-correlation in PyTorch, so the two spatial axes are reversed.
    """
    assert maps.shape==(320,64,64)
    v=F.pad(maps,(8,8,8,8)).reshape(320,5,8,2,5,8,2)
    u=v.sum((3,6))*.5
    return u.permute(2,4,0,1,3).reshape(64,320,5,5).flip((2,3)).contiguous()


class LatentScene(NamedTuple):
    q0:Tensor
    local:Tensor
    gate:Tensor
    rate:Tensor
    slope:Tensor
    static:Tensor


def position_major(v):
    return v.flatten(2).transpose(1,2).reshape(len(v),-1)


def gated(v,gate,k):
    """All intermediate maps are 16x16. Fixed tied kernels, no latent edits."""
    return F.conv_transpose2d(F.conv2d(v,k,padding=2)*gate,k,padding=2)


class AlignedPolicy(nn.Module):
    # Use exactly the same edit, no-repeat, greedy STOP and budget semantics.
    rollout=JointPolicy.rollout

    def __init__(self,width=24):
        super().__init__()
        self.register_buffer('kernel',torch.zeros(64,CHANNELS,5,5))
        self.static=nn.Sequential(nn.Linear(11,width),nn.SiLU(),nn.Linear(width,width))
        self.dynamic=nn.Linear(4,width,bias=False)
        self.context=nn.Sequential(nn.Linear(5,width),nn.SiLU(),nn.Linear(width,width))
        self.out=nn.Sequential(nn.SiLU(),nn.Linear(width,2))
        self.stop=nn.Sequential(nn.Linear(7,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.constant_(self.stop[-1].bias,-3.)

    def seed_kernel(self,path):
        from labels import digest
        if digest(path)!='5a63dce6af246d6fd41c368ae9442cfa1a8c49874df026ac0dc0d0595f385637':
            raise ValueError('G32 calibration mismatch')
        maps=torch.load(path,weights_only=True,map_location='cpu')['mean']
        self.kernel.copy_(pooled_filters(maps))

    def initial_embedding(self,inp,gate):
        return gated(inp.q-inp.y,gate,self.kernel)

    def prepare(self,inp):
        q=inp.q
        assert q.shape[1:]==(320,16,16) and torch.equal(q,inp.y.round())
        core,local=regions(inp.roi)
        roi=inp.roi.to(q)
        gate=F.pixel_unshuffle(F.avg_pool2d(.8*roi+.18*F.max_pool2d(roi,3,1,1),2),8)
        # Cache spatial features and entropy information. The policy sees no
        # decoder target. E is the diagonal of the gated tied projection.
        energy=F.conv_transpose2d(gate,self.kernel.square(),padding=2)
        slope=self.initial_embedding(inp,gate)
        rate=rate_features(inp)
        lin,sym=rate.unbind(1)
        count=q.ne(0).sum((2,3),keepdim=True).to(q)
        info=(2*(inp.y-q),q.asinh(),(q-inp.mu).asinh(),inp.sigma.clamp_min(.01).log(),
              lin.asinh(),sym.asinh(),count.log1p().expand_as(q),local.to(q).expand_as(q),
              core.to(q).expand_as(q),energy.log1p(),(energy*8).log1p())
        feat=torch.stack([position_major(v) for v in info],-1)
        return LatentScene(q,local.flatten(1),gate,rate,slope,self.static(feat))

    def predict(self,scene,q,cap,owner=None):
        return self.predict_state(scene,q,cap,owner)[0]

    def predict_state(self,scene,q,cap,owner=None):
        def get(x):
            return x if owner is None else x.index_select(0,owner)
        d=q-get(scene.q0)
        used=position_major(d).ne(0)
        count=used.sum(1).to(q)
        lin,sym=get(scene.rate).unbind(1)
        spent=(lin*d+sym*d.abs()).sum((1,2,3))
        # The interaction of every previous signed edit with every free address
        # is summarized by two tied convolutions. It depends only on current Qt.
        delta=position_major(gated(d,get(scene.gate),self.kernel))
        first=position_major(get(scene.slope))
        now=first+delta
        motion=torch.stack((first.asinh(),delta.asinh(),now.asinh(),now.abs().log1p()),2)
        left=(cap-count).clamp_min(0)
        ctx=torch.stack(((spent/5).asinh(),count/MAX_EDITS,left/MAX_EDITS,
                         left.clamp_min(1).reciprocal(),now.abs().amax(1).log1p()),1)
        h=get(scene.static)+self.dynamic(motion)+self.context(ctx)[:,None]
        score=self.out(h).masked_fill(used[:,:,None],-torch.inf)
        # Conditional action distribution is normalized over the entire signed grid.
        best=score.amax(1)
        stop=self.stop(torch.cat((ctx,best),1)).squeeze(-1)
        return Prediction(score.reshape(len(q),256,640),stop),now

    def step(self,scene,q,active,steps):
        active=active & (q.ne(scene.q0).sum((1,2,3))<steps)
        return JointPolicy.step(self,scene,q,active,steps)
