"""Verify the short inference interface against stored independent evaluations."""
import argparse
from pathlib import Path
from shared28 import (BASE,WORK,P_SHA,read,load,write,digest,stamp,fix_precision,from_checkpoint)
from protocol28 import policy_path
from inference28 import encode,edit,load_policy


def cpu(root,weights,report,output):
    fix_precision()
    model=load_policy(weights)
    proof=read(report)
    labels=read(root/'encoded/labels.json')
    rows=[]
    for r in proof['rows']:
        name=r['name']
        m=labels[name]
        f=root/'encoded'/m['group']/Path(name).with_suffix('.pt')
        assert digest(f)==m['cache_sha']
        data=load(f)
        q,path=edit(model,data['image'][None].float()/255.,data['roi'][None],
                    data['y'][None],data['mu'][None],data['sigma'][None],max_edits=r['cap'])
        v=data['y'].round().contiguous().clone()
        for k,d in path:
            v.view(-1)[k]+=d
        assert q[0].equal(v) and int(v.ne(data['y'].round()).sum())==len(path)
        same=list(map(list,path))==r['action_list']
        rows.append(dict(name=name,same=same,attempted=len(path),gpu=r['attempted']))
    assert len(rows)==80
    result=dict(device='cpu',model=digest(weights),exact=sum(r['same'] for r in rows),
                images=len(rows),data=rows)
    write(output,result)
    stamp('CPU_REPLAY',output,result['exact'],result['images'])


def gpu(weights,folder,method,output):
    from dev28 import DEVICE,Model,Coder,sha
    from base import Images
    fix_precision()
    db=Images()
    model=Model('L')
    policy=load_policy(weights,DEVICE)
    coder=Coder(model)
    logs=[]
    rows=[r for r in read(folder/'rows.json') if r['method']==method+'_32']
    assert len(rows)==664 and digest(weights)==read(folder/'config.json')['weights'][method]
    for j,r in enumerate(rows):
        n=r['name']
        image,core,box=db.read([n])
        b=encode(model,coder,policy,image,core,box,32)
        assert sha(b.packet)==r['sha'] and len(b.packet)==r['size']
        assert b.trial_bytes==r['trial_bytes'] and b.reverted==(r['reason']=='bytes')
        assert b.attempts==r['attempted'] and b.applied==r['edits']
        assert len(b.packet)<=b.baseline_bytes
        logs.append(dict(name=n,sha=r['sha'],baseline=b.baseline_bytes,final=len(b.packet),
                         attempted=b.attempts,sent=b.applied))
        if (j+1)%64==0:
            stamp('MATCH',method,j+1,len(rows))
    write(output,dict(model=digest(weights),exact=len(logs),device=DEVICE,records=logs))
    stamp('ENCODER_MATCH',method,len(logs))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path)
    p.add_argument('reference',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--cpu-cache',type=Path)
    p.add_argument('--method',default='Best')
    a=p.parse_args()
    if a.cpu_cache is None:
        gpu(a.weights,a.reference,a.method,a.output)
    else:
        cpu(a.cpu_cache,a.weights,a.reference,a.output)
