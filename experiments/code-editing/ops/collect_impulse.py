"""Extract fixed channel impulse samples and predicted-support data from training inputs."""
import argparse
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import propose, regions, sensitivity
from base import DEVICE, Model
from impulse import OFFSET, SIZE, STRIDE, context_rate, pack_support
from policy_data import partitions, train_images
from search import luma
from seq_reinforce import prepare


@torch.no_grad()
def sample_maps(net,s,h,err,sign,chunk):
    active = s.core[0,0].nonzero()
    if not len(active):
        raise ValueError('Empty predicted ROI cannot define a calibration center')
    iy,ix = (active[len(active)//2]//STRIDE).clamp(2,13).tolist()
    top,left = iy*STRIDE-OFFSET,ix*STRIDE-OFFSET
    out = []
    # No sign or location optimization. All channels use the same location.
    for channels in torch.arange(s.q.size(1),device=s.q.device).split(chunk):
        q = s.q.expand(len(channels),-1,-1,-1).clone()
        q[torch.arange(len(q),device=q.device),channels,iy,ix] += sign
        _,_,corr = net.tca(h.expand(len(q),-1,-1,-1),q)
        edited = net.g_s(q+.5*corr.tanh()).clamp(0,1)
        d = sign*(luma(edited)-luma(s.image)-err)
        out.append(d[:,top:top+SIZE,left:left+SIZE])
    return torch.cat(out), (iy,ix)


def atomic(data,path):
    temporary = path.with_suffix('.tmp')
    torch.save(data, temporary)
    temporary.replace(path)


@torch.no_grad()
def main(a):
    if DEVICE=='cuda':
        torch.cuda.set_per_process_memory_fraction(.28)
    names = partitions()['train']
    m,db = Model('L'), train_images()
    start = time.monotonic()
    a.out.mkdir(exist_ok=True)
    for key in ('calibration','context'):
        (a.out/key).mkdir(exist_ok=True)
    for i,name in enumerate(names[:a.count]):
        filename = Path(name).stem+'.pt'
        context = a.out/'context'/filename
        maps = a.out/'calibration'/filename
        calibrate = i<a.calibration and i<583 and not maps.exists()
        if context.exists() and not calibrate:
            continue
        s,z,h = prepare(m,db,name)
        error,grad = sensitivity(m.net,s,h)
        act = propose(m.net,s,grad,64,16)
        if not context.exists():
            stored = torch.load(a.bank/'train'/filename,weights_only=True,map_location=DEVICE)
            assert torch.equal(stored['ids'],act['ids']) and torch.equal(stored['delta'],act['delta'])
            correction,header = context_rate(m.net,s,h,act)
            x = dict(pack_support(error,regions(s))._asdict(),correction=correction,
                     header=header,ids=act['ids'],delta=act['delta'])
            assert all(v.isfinite().all() for v in x.values())
            atomic({k:v.cpu() for k,v in x.items()},context)
        if calibrate:
            sign = 1 if i%2==0 else -1
            impulse,position = sample_maps(m.net,s,h,error,sign,a.chunk)
            assert impulse.shape==(320,64,64) and impulse.isfinite().all()
            atomic(dict(impulse=impulse.half().cpu(),position=position,sign=sign),maps)
        if i%32==0 or calibrate or i+1==a.count:
            print(i+1,name,round(time.monotonic()-start,2),flush=True)
    if a.calibration:
        assert a.calibration<=min(a.count,583)
        items = [torch.load(a.out/'calibration'/(Path(n).stem+'.pt'),map_location='cpu',
                            weights_only=True)['impulse'].float() for n in names[:a.calibration]]
        sample = torch.stack(items)
        atomic(dict(mean=sample.mean(0),std=sample.std(0,unbiased=False),
                    names=names[:a.calibration]), a.out/f'impulses{a.calibration}.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--count',type=int,default=647)
    p.add_argument('--calibration',type=int,default=16)
    p.add_argument('--chunk',type=int,default=12)
    main(p.parse_args())
