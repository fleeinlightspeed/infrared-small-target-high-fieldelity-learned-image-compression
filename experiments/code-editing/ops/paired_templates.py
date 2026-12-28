"""Training-only centered finite differences for FTIC-L channel responses."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, Model, sha
from collect_impulse import atomic, sample_maps
from policy_data import partitions, train_images
from search import luma
from seq_reinforce import prepare


@torch.no_grad()
def collect(a):
    groups = partitions()
    fit = groups['train'][:583]
    db = train_images()
    names = [k for k in fit if db.cores[k]][:a.count]
    assert len(names)==a.count and not set(names)&set(groups['test']+groups['val'])
    assert 16<=a.count<=583
    a.out.mkdir(exist_ok=True)
    (a.out/'samples').mkdir(exist_ok=True)
    source = {Path(f).name:sha(Path(f).read_bytes()) for f in
              [__file__,*[sys.modules[k].__file__ for k in ('base','collect_impulse','seq_reinforce',
                                                             'search_student','impulse','models.flic')]]}
    meta = dict(names=names,chunk=a.chunk,source=source,fit=fit)
    path = a.out/'config.json'
    if path.is_file():
        assert meta==json.loads(path.read_text())
    else:
        path.write_text(json.dumps(meta,indent=1))
    model = Model('L')
    net = model.net
    start = time.monotonic()
    total = squares = difference = 0
    hashes = {}
    for i,name in enumerate(names,1):
        path = a.out/'samples'/(Path(name).stem+'.pt')
        if not path.is_file():
            s,z,h = prepare(model,db,name)
            corr = net.tca(h,s.q)[2]
            rec = net.g_s(s.q+.5*corr.tanh()).clamp(0,1)
            err = luma(rec)-luma(s.image)
            plus,p = sample_maps(net,s,h,err,1,a.chunk)
            minus,m = sample_maps(net,s,h,err,-1,a.chunk)
            assert p==m and plus.shape==minus.shape==(320,64,64)
            assert plus.isfinite().all() and minus.isfinite().all()
            iy,ix = p
            feature = torch.stack([v[0,:,iy,ix] for v in (s.q,s.y,s.mu,s.sigma,corr)],1)
            raw = luma(rec)[0,iy*16-24:iy*16+40,ix*16-24:ix*16+40]
            atomic(dict(name=name,positive=plus.half().cpu(),negative=minus.half().cpu(),
                        position=p,feature=feature.cpu(),local=raw.cpu().contiguous().clone()),path)
        d = torch.load(path,weights_only=True,map_location=DEVICE)
        assert name==d['name']
        x,y = d['positive'].float(),d['negative'].float()
        # sample_maps orients both signed responses toward a positive edit.
        total = total+x+y
        squares = squares+x.square()+y.square()
        difference = difference+x-y
        hashes[path.name] = sha(path.read_bytes())
        if i in (16,32,64,a.count):
            mean = total/(2*i)
            std = (squares/(2*i)-mean.square()).clamp_min(0).sqrt()
            even = difference/(2*i)
            atomic(dict(names=names[:i],mean=mean.cpu(),std=std.cpu(),even=even.cpu()),
                   a.out/f'map{i}.pt')
        if i==1 or i%4==0 or i==len(names):
            print(i,len(names),name,round(time.monotonic()-start,2),'peak MiB',
                  round(torch.cuda.max_memory_allocated()/2**20) if DEVICE=='cuda' else 0,flush=True)
    (a.out/'hashes.json').write_text(json.dumps(hashes,indent=1))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=96)
    p.add_argument('--chunk',type=int,default=24)
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    collect(p.parse_args())
