"""Check packed flag accounting against the real writer and S24 prefix parity."""
from pathlib import Path
import struct
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dynamic_codec import Options,select
from dynamic_prefix import bitmap,choose,observe,FEATURES
from edit_world import observe as make_obs
from impulse import channel_header_bits
from pack import MODE,prepare_header
from response_policy import Trace,indicators
from test_response_policy import fake


def header():
    rng=np.random.default_rng(171)
    for trial in range(12):
        q=np.zeros((1,320,16,16),dtype=np.float32)
        q.ravel()[rng.choice(q.size,25*trial,replace=False)]=rng.choice([-1,1],25*trial)
        # Open a parent twice and close two different nonzeros within one child.
        q.ravel()[:2048]=0
        q.ravel()[1024:1026]=1
        ix=np.r_[0,260,1024,1025,rng.choice(np.arange(2048,q.size),28,replace=False)]
        sign=np.r_[1,-1,-1,-1,rng.choice([-1,1],28)].astype('float32')
        _,actual,corr,_,_=bitmap(q,ix,sign)
        expected=channel_header_bits(torch.tensor(q),torch.tensor(ix),torch.tensor(sign)).numpy()
        np.testing.assert_array_equal(actual-corr,expected.cumsum())
        baseline=len(prepare_header(q,MODE))
        for i,(k,d) in enumerate(zip(ix,sign,strict=True)):
            q.ravel()[k]+=d
            # Symbols stay between -2 and 2, so the range fields have constant size.
            assert 8*(len(prepare_header(q,MODE))-baseline)==actual[i]
    assert not bitmap(q,[],[])[1].size


def parity():
    torch.manual_seed(411)
    torch.set_num_threads(1)
    q=torch.zeros(1,320,16,16)
    packet=struct.pack('>4s6I',b'FLX1',256,256,4,4,21,12)+bytes([2])+bytes(128)
    obs=make_obs(fake(1,24),torch.arange(24))
    base=obs.distortion.initial[0]
    empty=dict(x=[],gain=[],valid=[])
    assert choose(empty,'last')==0
    for count in range(25):
        for tail in (0,1):
            if not count and not tail:
                continue
            trace=[]
            for i in range(count+tail):
                base_error=base+(torch.rand(4)-.6)*20
                trace.append(Trace(torch.tensor([[i+1 if i<count else 0]]),base_error.view(1,1,4),
                                   torch.randn(1,1)*7))
            if tail and count:
                trace[-1]=Trace(trace[-1].choice,trace[-2].error,trace[-2].spent)
            x=observe(q,packet,obs,trace)
            u=indicators(trace,24)[:,0,0]
            for rule in ('last','peak'):
                j,_=select(trace,u,None,base,Options(steps=24,selection=rule))
                assert choose(x,rule)==min(j,count)
            assert len(x['x'])==count
            for rule in ('bits','calibrated'):
                cols=list(FEATURES[:2] if rule=='bits' else FEATURES)
                model=dict(columns=cols,bias=0.,mean=[0.]*len(cols),scale=[1.]*len(cols),
                           weight=[0.]*len(cols))
                selected=choose(x,rule,model)
                valid=[i for i,v in enumerate(x['valid'],1) if v]
                assert selected==max(valid,key=lambda i:x['gain'][i-1],default=0)


if __name__=='__main__':
    header()
    parity()
    print('384 prefix headers, activity interactions, STOP, original choice and predicted gain checked')
