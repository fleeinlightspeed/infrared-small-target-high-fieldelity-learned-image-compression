"""Learn whether to keep editing based only on the current latent and action scores."""
import torch
from torch import nn
from markov import Prediction,JointPolicy,build


def features(scene,q,cap,pred,now):
    """Use the embedding that already supplied the current action logits."""
    current=now.reshape(len(q),256,320).transpose(1,2).reshape_as(q)
    d=q-scene.q0
    used=d.ne(0)
    n=used.sum((1,2,3)).to(q)
    linear,symmetric=scene.rate.unbind(1)
    change=linear*d+symmetric*d.abs()
    spent=change.sum((1,2,3))
    deviation=change.abs().sum((1,2,3))
    logits=pred.logits.flatten(1)
    # Confidence features use reductions only. No candidate reconstruction.
    peak=logits.amax(1)
    mass=logits.logsumexp(1)-peak
    size=scene.gate.sum((1,2,3))
    init=scene.slope.flatten(1).norm(dim=1)
    now=current.flatten(1).norm(dim=1)
    amp=current.abs().flatten(1).amax(1)
    available=current.masked_fill(used,0.).abs().flatten(1).amax(1)
    within=(used.flatten(2)&scene.local[:,None]).sum((1,2)).to(q)
    return torch.stack((n/32,n.log1p(),(cap-n)/32,(spent/5).asinh(),
                        (deviation/5).log1p(),peak/5,mass,pred.stop/5,
                        size.log1p(),init.log1p(),now.log1p(),
                        (now+1).log()-(init+1).log(),amp.log1p(),
                        available.log1p(),within/32),1)


class StopHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(15))
        self.register_buffer('scale',torch.ones(15))
        self.mlp=nn.Sequential(nn.Linear(15,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,x):
        return self.mlp(((x-self.center)/self.scale).clamp(-6,6)).squeeze(-1)


class PrefixPolicy(nn.Module):
    """The action distribution is unchanged. Only an earlier STOP can be added."""
    rollout=JointPolicy.rollout
    def __init__(self,base):
        super().__init__()
        self.base=build(base).requires_grad_(False)
        self.head=StopHead()

    def prepare(self,inp):
        return self.base.prepare(inp)

    def predict(self,scene,q,cap,owner=None):
        if owner is not None:
            scene=type(scene)(*(v.index_select(0,owner) for v in scene))
        pred,now=self.base.predict_state(scene,q,cap)
        x=features(scene,q,cap,pred,now)
        return Prediction(pred.logits,torch.maximum(pred.stop,self.head(x)))

    def step(self,scene,q,active,steps):
        allowed=active & (q.ne(scene.q0).sum((1,2,3))<steps)
        return JointPolicy.step(self,scene,q,allowed,steps)
