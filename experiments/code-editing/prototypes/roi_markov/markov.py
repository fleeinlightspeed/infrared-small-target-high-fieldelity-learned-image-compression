"""Dense, memoryless policy for actual integer FTIC-L states. PyTorch only."""
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch import nn,Tensor
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'roi_joint'))
from joint import (JointPolicy, Encoded, Prediction, Inputs, CHANNELS, MAX_EDITS, Move,
                   action_id, unpack, check_budget)


class Scene(NamedTuple):
    initial: Encoded
    y: Tensor
    q0: Tensor
    local: Tensor
    rate: Tensor


def rate_features(inp):
    """Frozen initial Gaussian estimate for observed changes only, in bits.

    No codec call. This ignores changes to the conditional context. It does
    not impose a feasibility rule or determine whether a packet is sent.
    """
    q=inp.q
    def cost(z):
        d=(z-inp.mu).abs()
        scale=inp.sigma.clamp_min(.01)
        p=.5*(torch.erfc((d-.5)*.7071067811865476/scale)-
              torch.erfc((d+.5)*.7071067811865476/scale))
        return -p.clamp_min(1/65536).log2()
    zero=cost(q)
    pos,neg=cost(q+1),cost(q-1)
    return torch.stack((.5*(pos-neg),.5*(pos+neg)-zero),1)


class StatePolicy(JointPolicy):
    """Add a current-state encoder to the existing joint spatial/channel head.

    A skip connection with zero-initialized output allows an exact warm start.
    Every decision sees Qt. The policy never receives actions in time order.
    """
    def __init__(self, dim=32, head='pair', width=48):
        super().__init__(dim=dim,head=head)
        self.now=nn.Sequential(nn.Conv2d(CHANNELS*3,width,1,bias=False),
                               nn.GroupNorm(8,width),nn.SiLU())
        self.mix=nn.Sequential(nn.Conv2d(width+64,width,3,padding=1,bias=False),
                               nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,64,1))
        self.budget=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,65))
        for mod in (self.mix[-1],self.budget[-1]):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def prepare(self,inp:Inputs):
        initial=super().prepare(inp)
        return Scene(initial,inp.y,initial.q0,initial.local,rate_features(inp))

    def state(self,scene,q,cap,owner=None):
        def get(x):
            return x if owner is None else x.index_select(0,owner)
        delta=q-get(scene.q0)
        count=delta.abs().sum((1,2,3))
        left=(cap-count).clamp_min(0)
        linear,symmetric=get(scene.rate).unbind(1)
        change=linear*delta+symmetric*delta.abs()
        spent=change.sum((1,2,3))
        # Signed and unsigned changes of log likelihood, elapsed and remaining steps.
        total=change.abs().sum((1,2,3))
        info=torch.stack(((spent/5).asinh(),(total/10).asinh(),
                          count/MAX_EDITS,left/MAX_EDITS),1)
        budget=self.budget(info)
        # Keep each channel's exact rounding offset; no stale latent, RNN or image synthesis.
        state=self.now(torch.cat((get(scene.y)-q,q.asinh(),delta),1))
        stable=get(scene.initial.features)
        grid=stable+self.mix(torch.cat((state,stable),1))+budget[:,:64,None,None]
        return Encoded(get(scene.q0),grid,get(scene.local),get(scene.initial.bias),
                       get(scene.initial.summary)),budget[:,64]

    def predict(self,scene,q,cap,owner=None):
        current,stop=self.state(scene,q,cap,owner)
        result=super().predict(current,q,cap)
        return Prediction(result.logits,result.stop+stop)

    def step(self,scene,q,active,steps):
        # The external caller may also step a state manually at the budget limit.
        allowed=active & (q.ne(scene.q0).sum((1,2,3))<steps)
        return super().step(scene,q,allowed,steps)


def build(arch):
    spec=dict(arch)
    kind=spec.pop('kind','joint')
    if kind=='joint':
        return JointPolicy(**spec)
    if kind=='state':
        return StatePolicy(**spec)
    if kind=='aligned':
        from aligned import AlignedPolicy
        return AlignedPolicy(**spec)
    if kind=='guided':
        from hints import GuidedPolicy
        return GuidedPolicy(**spec)
    if kind=='prefix':
        from halt import PrefixPolicy
        return PrefixPolicy(**spec)
    raise ValueError(kind)


def from_checkpoint(path,device='cpu'):
    saved=torch.load(path,map_location=device,weights_only=True)
    net=build(saved['arch']).to(device)
    net.load_state_dict(saved['weights'],strict=True)
    return net.eval().requires_grad_(False)


def initialize(arch,source=None):
    net=build(arch)
    if source:
        saved=torch.load(source,map_location='cpu',weights_only=True)
        missing,unexpected=net.load_state_dict(saved['weights'],strict=False)
        if unexpected or any(not k.startswith(('mix.','now.','budget.')) for k in missing):
            raise RuntimeError((missing,unexpected))
        if saved['arch'].get('kind','joint')==arch['kind']:
            assert not missing
    return net
