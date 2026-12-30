"""Exercise the packaged estimators and validate all routing boundaries on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as Record

import torch
import torch.nn.functional as F

from reduced_delta import load_delta
from reduced_infer import estimator_path
from reduced_proxy import load_proxy
from reduced_route import route


@torch.no_grad()
def test(root):
    torch.set_num_threads(4)
    torch.manual_seed(1277)
    jobs = json.loads((root/'ops/follow664_reduced.json').read_text())
    jobs += json.loads((root/'ops/area_reduced.json').read_text())
    for job in jobs:
        if job['mode']=='route':
            tiers,cutoffs = job['branches'],job['thresholds']
            assert tiers[0]==route(0.,cutoffs,tiers)
            for lower,t,upper in zip(tiers,cutoffs,tiers[1:]):
                assert lower==route(t-1.e-5,cutoffs,tiers)
                assert upper==route(t,cutoffs,tiers)
    for thresholds,branches in [([1.,1.],['L','R2','R4']),([.1],['L']),([],['bad'])]:
        try:
            route(20.,thresholds,branches)
        except ValueError:
            continue
        raise AssertionError('Invalid budget table accepted')
    y = torch.randn(1,320,16,16)*.3
    q = y.round()
    corr = y*.1
    core = torch.zeros(1,1,256,256)
    core[:,:,127:131,122:127] = 1
    s = Record(y=y,q=q,mu=y*.2,sigma=y.abs(),image=torch.rand(1,3,256,256),core=core,
               box=F.max_pool2d(core,13,1,6))
    scene = Record(state=s,corr=corr)
    maps = torch.randn(320,64,64)*.05
    index = json.loads((root/'weights/estimators.json').read_text())
    assert len(index) in (4,6,7,8)
    for key,file in index.items():
        path = estimator_path(None,'missing','not_used',key)
        assert path.name==file and sha256(path.read_bytes()).hexdigest()==key
        if file=='delta.pt':
            predict = load_delta(path,'cpu')
            candidate = q.clone()
            candidate[:,0,7,7]+=1.
            ref = torch.zeros(1,256,256)
            err,var = predict((q,corr,ref),scene,ref+100,candidate,corr,(maps,maps.abs()))
            assert var.shape==err.shape and torch.isfinite(var).all() and (var>=0).all()
        else:
            predict = load_proxy(path,'cpu')
            err = predict(scene,maps)
        assert err.shape==(1,256,256) and torch.isfinite(err).all()
        print(file,'shape and values OK',flush=True)
    print('All packaged models and routing boundaries passed',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    test(p.parse_args().root)
