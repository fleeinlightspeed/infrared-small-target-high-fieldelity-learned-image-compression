"""Wall-clock measurements with a live single-image FTIC-L encoder.

Call only after policy selection on an otherwise idle GPU. The same 80 frames
are used for all policies in randomized paired order. Includes baseline and
trial entropy coding. Excludes input I/O and upstream detector time.
"""
from pathlib import Path
import argparse
import random
import os
import subprocess
import torch
import numpy as np
from shared28 import WORK,P_SHA,BASE,fix_precision,from_checkpoint,read,write,digest,stamp
from inference28 import encode,reject_synthesis
from measure_fraction import write_csv


def peer_count():
    devices=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'],text=True)
    return sum(bool(line.strip()) and int(line)!=os.getpid() for line in devices.splitlines())


def targets(work,ref):
    s=read(work/'rl_seed.json')['seed']
    lock=read(work/'grpo/selection.json')
    b=lock['best']
    m=work/s['group']
    t=work/'grpo'/b['trial']
    entries={'P':(ref,work/'val_P.json',P_SHA),
             'Imit':(m/'policy'/f"epoch_{s['epoch']:03d}.pt",m/'epochs'/f"epoch_{s['epoch']:03d}.json",s['sha']),
             'Grpo':(t/f"block_{b['block']:04d}.pt",t/f"validation_{b['block']:04d}.json",b['sha'])}
    for path,record,sha in entries.values():
        assert digest(path)==sha and read(record)['cap']==32
    return entries


@torch.no_grad()
def measure(repeats,file):
    from dev28 import DEVICE,Model,Coder,train_images,now,sha
    assert repeats>0 and not file.exists()
    fix_precision()
    db=train_images()
    model=Model('L')
    coder=Coder(model)
    choices=targets(WORK,BASE/'stop/chosen.pt')
    students={k:from_checkpoint(p,DEVICE) for k,(p,_,_) in choices.items()}
    meta={k:read(doc)['rows'] for k,(_,doc,_) in choices.items()}
    names=[r['name'] for r in meta['P']]
    assert len(names)==80
    sources=[db.read([name]) for name in names]
    info=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
              threads=torch.get_num_threads(),repetitions=repeats,seed=20181228,
              weights={k:s for k,(_,_,s) in choices.items()},script=digest(__file__),
              interface=digest(Path(__file__).with_name('inference28.py')),
              selection=digest(WORK/'grpo/selection.json'),input_count=len(names),
              detector_included=False,peers=[])
    keys=['L',*students]
    def run(j,key):
        x,roi,box=sources[j]
        start=now()
        if key=='L':
            y,z=model.enc(x,box)
            output=coder.encode(y.round(),z.round())
            edits=0
        else:
            coded=encode(model,coder,students[key],x,roi,box,32)
            output=coded.packet
            edits=coded.attempts
        elapsed=now()-start
        r=meta[key if key!='L' else 'P'][j]
        assert r['name']==names[j]
        assert sha(output)==r['base_sha' if key=='L' else 'sha']
        assert edits==(0 if key=='L' else r['attempted'])
        return dict(name=names[j],student=key,seconds=elapsed,sha=sha(output),
                    attempted=edits,size=len(output))
    guard=model.net.g_s.register_forward_pre_hook(reject_synthesis)
    rows=[]
    try:
        rng=random.Random(info['seed'])
        info['peers'].append(peer_count())
        for j in range(5):
            for tag in keys:
                run(j,tag)
        start=now()
        for rep in range(1,repeats+1):
            order=list(range(len(names)))
            rng.shuffle(order)
            for i,j in enumerate(order):
                tags=keys.copy()
                rng.shuffle(tags)
                for k,tag in enumerate(tags):
                    rows.append(dict(run(j,tag),rep=rep,pair=i,slot=k))
                if (i+1)%20==0:
                    info['peers'].append(peer_count())
                    stamp('TIME_PROGRESS',rep,i+1,'s',round(now()-start,2),'others',info['peers'][-1])
    finally:
        guard.remove()
    assert len(rows)==repeats*320
    write(file,dict(spec=info,rows=rows))
    stamp('TIME_DONE',digest(file),len(rows),'max other compute processes',max(info['peers']))


def summarize(root,out):
    x=read(root/'grpo/timing.json')
    spec=x['spec']
    assert spec['script']==digest(__file__)
    assert spec['interface']==digest(Path(__file__).with_name('inference28.py'))
    assert spec['selection']==digest(root/'grpo/selection.json')
    sources=targets(root,root/'reference/P.pt')
    assert spec['weights']=={k:s for k,(_,_,s) in sources.items()}
    n=spec['repetitions']
    groups=['L',*sources]
    names=[v['name'] for v in read(root/'val_P.json')['rows']]
    assert len(x['rows'])==len(groups)*n*len(names)
    actual={(v['name'],v['rep'],v['student']):v for v in x['rows']}
    assert len(actual)==len(x['rows'])
    raw={}
    for k in groups:
        reference=read(sources['P' if k=='L' else k][1])['rows']
        for r in reference:
            for rep in range(1,n+1):
                v=actual[r['name'],rep,k]
                assert v['sha']==r['base_sha' if k=='L' else 'sha']
                assert v['size']==r['base_bytes' if k=='L' else 'size']
                assert v['seconds']>0
        raw[k]=1000.*np.asarray([[actual[m,j,k]['seconds'] for j in range(1,n+1)] for m in names])
    rows=[]
    for k in groups:
        m=np.median(raw[k],axis=1)
        ref=np.median(raw['L'],axis=1)
        rows.append(dict(model=k,device=spec['device'],images=len(names),repeats=n,
            max_other_processes=max(spec['peers']),median_ms=np.median(m),mean_ms=m.mean(),
            p90_ms=np.quantile(m,.90),ratio_mean=m.mean()/ref.mean(),
            median_extra_ms=np.median(m-ref),mean_extra_ms=(m-ref).mean()))
    write_csv(out/'encoding_time.csv',rows)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--summary',type=Path,nargs=2)
    a=p.parse_args()
    if a.summary:
        print(summarize(*a.summary))
    else:
        measure(a.repeats,WORK/'grpo/timing.json')
