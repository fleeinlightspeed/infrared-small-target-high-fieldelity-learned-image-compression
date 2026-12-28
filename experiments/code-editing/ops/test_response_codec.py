"""Check strict file cap, sign, zero-budget path, repeated passes and input isolation."""
from types import SimpleNamespace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

import torch
from response_codec import Options, encode_policy, probe_state, choose_checkpoint
from search_student import State
from test_seq_steps import Codec


class Frozen(Codec):
    def _likelihood(self,q,sigma,mu):
        return torch.where(q>1,.9999,.99)+0.*mu


class Coder:
    def __init__(self, excess):
        self.count = 0
        self.excess = excess

    def encode(self,q,z):
        self.count += 1
        return b'FLX1'+bytes(8+self.excess)


class AlwaysEdit(torch.nn.Module):
    def forward(self,features,valid):
        scores = torch.ones_like(valid,dtype=features.dtype).masked_fill(~valid,-torch.inf)
        return torch.cat([scores.new_zeros(*scores.shape[:-1],1),scores],-1)


def main():
    torch.manual_seed(4478)
    torch.set_num_threads(2)
    q = torch.ones(1,4,16,16)
    y = q+.2*torch.rand_like(q)
    m = torch.ones(1,1,256,256)
    s = State(y,q,q,q+1,m.expand(1,3,-1,-1),m,m)
    model, actor = SimpleNamespace(net=Frozen()), AlwaysEdit()
    base = b'FLX1'+bytes(8)
    db = Coder(0)
    table = probe_state(model.net,s,q,None,Options(64,16))
    table['gt_initial'] = torch.full((1,1),float('nan'))
    for steps in (0,4,7,16,32):
        for cache in (None, table):
            frame, edited, stat = encode_policy(model,db,s,q,q,base,actor,Options(8,0,steps,8,2.,4),
                                                initial_probes=cache)
            assert len(frame)<=len(base)
            assert (edited-q).abs().sum() == steps
            assert (edited-q).abs().max()<=1
            assert stat['passes'] == (steps+3)//4
    assert db.count==8
    for excess in (1,10):
        db = Coder(excess)
        packet,edited,stat = encode_policy(model,db,s,q,q,base,actor,Options(8,0,8))
        assert db.count==1 and packet==base and edited.equal(q) and stat['reason']=='bytes'
    no_core = s._replace(core=m*0)
    assert encode_policy(model,db,no_core,q,q,base,actor,Options())[2]['passes']==0
    assert q.eq(1).all()
    base_error = torch.tensor([10.,10.,10.,1000.])
    visits = [(q,base_error*e,torch.tensor(cost),i)
              for i,(e,cost) in enumerate([(.9,-8.),(.7,-3.),(.8,-4.),(.5,2.)],1)]
    assert choose_checkpoint(visits,base_error,2.)[-1]==2
    assert choose_checkpoint(visits,base_error,4.)[-1]==3
    assert choose_checkpoint(visits,base_error,50.)[-1]==4
    opts = Options(8,0,32,8,2.,4,max_passes=3,keep_best=True)
    db = Coder(0)
    history = []
    packet,q1,info = encode_policy(model,db,s,q,q,base,actor,opts,path_log=history)
    assert info['passes']==3 and info['path_edits']==12 and info['attempted']<=12
    assert db.count==1 and info['reconstructions']==4 and info['image_backward']==3
    assert int((q1!=q).sum())==info['attempted']
    assert len(history)==info['path_edits']==len({step['position'] for step in history})
    rebuilt = q.clone()
    for step in history[:info['attempted']]:
        rebuilt.flatten()[step['position']] += step['delta']
    assert rebuilt.equal(q1)
    p2,q2,t2 = encode_policy(model,Coder(0),s,q,q,base,actor,opts)
    assert packet==p2 and q2.equal(q1) and t2==info
    for mode in ['first','score','trajectory']:
        test = Options(direct=16,saving=4,steps=8,world='conv',refine=6,refine_saving=2,strategy=mode)
        templates = (torch.randn(4,64,64)*.02,torch.ones(4,64,64)*.01,None)
        code,changed,stat = encode_policy(model,Coder(0),s,q,q,base,actor,test,templates=templates)
        assert len(code)<=len(base) and stat['probes']==8 and stat['passes']==1
        assert stat['image_backward']==0 and stat['rate_backward']==0
        assert int((changed!=q).sum())<=8
    expanded = Options(direct=128,saving=16,steps=8,world='conv')
    result,adjusted,stat=encode_policy(model,Coder(0),s,q,q,base,actor,expanded,templates=templates)
    assert stat['probes']==0 and stat['image_backward']==0 and stat['passes']==1
    from target_confidence import SpatialWeights
    from action_bank import regions
    from impulse import pack_support
    error = torch.zeros_like(m[:,0],requires_grad=True)
    for kind in ['inner','posterior','blend']:
        weights = SpatialWeights(kind)
        mask = weights(regions(s),error)
        assert torch.equal(mask,weights(regions(s),error+20))
        assert mask[:,3].eq(1).all() and not mask.requires_grad
        assert torch.equal(pack_support(error,mask,soft=True).mask,mask[0,:3].flatten(1))
        for mode in ('conv','gradient'):
            spatial = Options(direct=64,saving=8,steps=8,refresh=4,world=mode,
                              spatial=kind,max_passes=2,keep_best=True)
            test = encode_policy(model,Coder(0),s,q,q,base,actor,spatial,templates=templates)
            assert len(test[0])<=len(base) and test[2]['probes']==0
    print('Byte cap, input isolation, cached responses, unique integer edits and horizon passed')


if __name__ == '__main__':
    main()
