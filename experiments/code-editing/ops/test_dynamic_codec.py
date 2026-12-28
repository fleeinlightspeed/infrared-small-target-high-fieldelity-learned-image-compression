"""In-memory checks of guard, trajectory and exact agreement of the control."""
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dynamic_codec import Options, Scene, correct, make_table
from dynamic_policy import DynamicActor
from response_codec import Options as Prior, encode_policy
from response_policy import ResponseActor
from search_student import State
from test_response_codec import Frozen


class Coder:
    def __init__(self,extra):
        self.count = 0
        self.extra = extra

    def encode(self,q,r,dy=1.):
        self.count += 1
        return b'FLX1'+bytes(8+self.extra)


def main():
    torch.manual_seed(12)
    torch.set_num_threads(2)
    q = torch.ones(1,4,16,16)
    m = torch.ones(1,1,256,256)
    s = State(q+.4*torch.rand_like(q),q,q,q+1,m.expand(-1,3,-1,-1),m,m)
    packet = b'FLX1'+bytes(8)
    net = Frozen()
    scene = Scene(packet,s,q,q,torch.zeros_like(q),1.,0.)
    templates = torch.randn(4,64,64)*.01,torch.ones(4,64,64)*.01,None
    teacher = ResponseActor()
    for key in ('teacher','rule'):
        actor = teacher if key=='teacher' else None
        before = encode_policy(SimpleNamespace(net=net),Coder(0),s,q,q,packet,actor,
                               Prior(128,16,16,refresh=16,world='conv',max_passes=1,keep_best=True,reserve=3.),
                               templates=templates)
        after = correct(net,Coder(0),scene,actor,Options(mode=key),templates)
        assert before[0]==after[0] and torch.equal(before[1],after[1])
        assert all(before[2][k]==after[2][k] for k in ('planned','attempted','reason','trial_bytes'))
    obs = make_table(net,scene,Options(),templates)
    actor = DynamicActor(rate_head=True).eval()
    # A noiseless synthetic set forces moves, improving the input intensity.
    mask = obs.valid & (obs.delta>0) & (obs.ids<3*256)
    field = obs.distortion
    obs = obs._replace(valid=mask,rate=-torch.ones_like(obs.rate),
                       distortion=field._replace(first=-4096*torch.ones_like(field.first),
                                                 cross=torch.zeros_like(field.cross)))
    assert mask.any()
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        actor.move.bias.fill_(1.)
    calls = []
    actor.register_forward_hook(lambda mod,arg,out:calls.append(1))
    for steps in range(33):
        for mode in ['last','risk','expected','peak']:
            for extra in (0,1):
                cfg = Options(steps=steps,selection=mode)
                coder = Coder(extra)
                calls.clear()
                log = []
                out,q1,stats = correct(net,coder,scene,actor,cfg,templates,obs=obs,log=log)
                assert len(out)<=len(packet) and coder.count<=1
                assert stats['probes']==stats['image_backward']==stats['rate_backward']==0
                assert len(calls)==stats['actor_calls']==(steps>0)
                assert (q1-q).abs().max()<=1 and int((q1!=q).sum())<=steps
                assert len(log)==len(set(t['position'] for t in log))<=steps
                if extra or not steps:
                    assert out==packet and q.equal(q1)
                    if steps:
                        assert stats['reason']=='bytes'
                else:
                    assert stats['reason']=='accepted', (steps,mode,stats)
    none = scene._replace(state=s._replace(core=m*0))
    calls.clear()
    out,q1,_ = correct(net,Coder(0),none,actor,Options(),templates)
    assert not calls and q1.equal(q) and out==packet
    print('Controls match. All 33 budgets x four prefix rules x two byte outcomes checked.')


if __name__=='__main__':
    main()
