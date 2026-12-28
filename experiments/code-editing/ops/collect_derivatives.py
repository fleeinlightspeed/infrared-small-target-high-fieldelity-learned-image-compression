"""Training-only labels for testing how well a convolution predicts the decoder VJP.

No ground-truth masks or test images are opened.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import regions
from base import DEVICE, Model, sha
from policy_data import partitions, train_images
from search import luma
from seq_reinforce import prepare
from template_world import convolutional_gradient


@torch.no_grad()
def entry(model,db,name):
    s,r,h = prepare(model,db,name)
    masks = regions(s)
    w = (masks[:,:3]*s.q.new_tensor([.8,.18,.02])[None,:,None,None]).sum(1)
    with torch.enable_grad():
        v = s.q.detach().requires_grad_(True)
        mu,sd,corr = model.net.tca(h,v)
        decoded = model.net.g_s(v+.5*corr.tanh()).clamp(0.,1.)
        lum = luma(decoded)
        error = lum-luma(s.image)
        g, = torch.autograd.grad((error.square()*w).sum(),v,retain_graph=True)
        # Include the old global distortion coefficient only in the second label.
        full, = torch.autograd.grad((error.square()*(w+.002)).sum(),v)
    return dict(weights=w[0],error=error.detach()[0],lum=lum.detach()[0],q=s.q[0].short(),
                delta=(s.y-s.q)[0].half(),sd=s.sigma[0].half(),mu=s.mu[0].half(),
                corr=corr.detach()[0].tanh().half(),label=g[0],full=full[0])


def run(a):
    split = partitions()
    fit = split['train'][:583]
    hold = split['train'][583:]
    names = fit+hold
    assert not set(names).intersection(split['val']+split['test'])
    (a.out/'data').mkdir(parents=True,exist_ok=True)
    meta = dict(fit=fit,hold=hold,source={Path(f).name:sha(Path(f).read_bytes()) for f in [__file__,*[
            sys.modules[k].__file__ for k in ('base','action_bank','seq_reinforce','policy_data',
                                              'models.flic','models.tca')]]})
    path = a.out/'config.json'
    if path.exists():
        assert json.loads(path.read_text())==meta
    else:
        path.write_text(json.dumps(meta,indent=1))
    model,db = Model('L'),train_images()
    start = time.monotonic()
    hashes = {}
    for i,name in enumerate(names):
        path = a.out/'data'/(Path(name).stem+'.pt')
        if not path.exists():
            row = entry(model,db,name)
            assert all(t.isfinite().all() for t in row.values())
            torch.save({k:v.cpu().contiguous().clone() for k,v in row.items()},path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        hashes[path.name] = sha(path.read_bytes())
        if i%32==0 or i+1==len(names):
            print(i+1,len(names),name,round(time.monotonic()-start,2),'s',flush=True)
    (a.out/'hashes.json').write_text(json.dumps(hashes,indent=1))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    run(p.parse_args())
