"""Paired collection experiments, unrelated to the 20% training quota.

All arms use the same initial collector, RNG order and maximum G32 query
budget. The normal trajectory includes a STOP *decision* whenever reached
before t=32. Exact duplicate states may share a frozen G32 label.
"""
import argparse
import random
from pathlib import Path
import time
import torch

from shared28 import (CACHE,CONFIG,SOFT,WORK,CAP,FROZEN_SHA,bind,digest,fix_precision,
                      from_checkpoint,load,read,save,split80,stamp,write)
from protocol28 import ARMS,QUERY,round_dir,source
from visits28 import rollouts,sample_decisions

FIELDS=('ids','logits','stop_logit','stop')


def plan(arm,paths,normal,seed):
    names=list(paths)
    assert all(len(path)==CAP and 0<=normal[n]<=CAP for n,path in paths.items())
    # Pick a random half of *images*, not half of all STOP decisions.
    if arm=='C':
        extend=set(names)
    elif arm=='N':
        extend=set()
    elif arm=='M':
        extend=set(random.Random(seed+91000).sample(names,(len(names)+1)//2))
    else:
        raise ValueError(arm)
    actual={n:p if n in extend else p[:normal[n]] for n,p in paths.items()}
    # A uniform random ordering with its first block identical to round C01.
    first,_,limit=sample_decisions(paths,seed)
    assert limit==QUERY
    keys=[(n,t) for n in names for t in range(min(len(actual[n])+1,CAP))]
    shared=[(n,t) for n,t in keys if t in first[n]]
    more=[(n,t) for n,t in keys if t not in first[n]]
    remaining=min(len(keys),limit)-len(shared)
    extra=random.Random(seed+39000).sample(more,remaining)
    times={n:[] for n in names}
    for n,t in shared+extra:
        times[n].append(t)
    for ts in times.values():
        ts.sort()
        assert len(ts)==len(set(ts))
    return dict(paths=actual,normal_stops=normal,times=times,visited=len(keys),
                selected=len(shared)+len(extra),seed=seed,ignore=sorted(extend))


def matching_labels(items,n,path):
    result={}
    for records in items:
        r=records[n]
        for j,t in enumerate(r['times']):
            if t>len(path) or sorted(path[:t])!=sorted(r['path'][:t]):
                continue
            result[t]=({k:r[k][j] for k in FIELDS},r['check'] if t==0 else None)
    return result


@torch.no_grad()
def run(arm,i):
    fix_precision()
    import collect as g
    start=time.monotonic()
    root=round_dir(arm,i)/'visits'
    (root/'fit').mkdir(exist_ok=True,parents=True)
    fp=source(arm,i)
    seed=20100+i
    names=split80()[0]
    assert digest(CONFIG)==FROZEN_SHA
    meta=dict(student=digest(fp),config=FROZEN_SHA,labels=digest(CACHE/'labels.json'),
              names=names,code=digest(__file__),teacher_code=digest(g.__file__),
              groups=['fit'],seed=seed,caps=[CAP],arm=arm,ignore=ARMS[arm],
              initial=False,sampled_initial=True,old=False,torch=str(torch.__version__))
    bind(root/'manifest.json',meta)
    if (root/'plan.json').exists():
        spec=read(root/'plan.json')
        assert spec['student']==digest(fp) and list(spec['paths'])==names
    else:
        if i==1:
            ref=read(round_dir('C',1)/'visits/plan.json')
            assert ref['student']==digest(fp)
            paths,normal=ref['paths'],ref['normal_stops']
        else:
            policy=from_checkpoint(fp,g.DEVICE)
            paths,normal=rollouts(policy,names,read(CACHE/'labels.json'),CACHE,g.DEVICE)
            del policy
        spec=dict(plan(arm,paths,normal,seed),student=digest(fp))
        bind(root/'plan.json',spec)
    paths,times,normal=spec['paths'],spec['times'],spec['normal_stops']
    stats=dict(images=len(names),visited=spec['visited'],selected=spec['selected'],
               ratio=spec['selected']/spec['visited'],moves=sum(map(len,paths.values())),
               sampled_images=sum(bool(ts) for ts in times.values()),
               student_stop=sum(len(p)<CAP for p in paths.values()),
               natural_length=sum(normal.values())/len(normal),
               beyond_natural=sum(t>normal[n] for n in names for t in times[n]),
               late=sum(t>=16 for n in names for t in times[n]),
               ignored_images=len(spec['ignore']),states=0,origins=0,stops=0,matches=0,
               sampled_stop=0,off_path=0,matches_after_first=0,max_origin_error=0.,reused=0)
    stamp('SAMPLE',root.parent.name,stats)
    past=[]
    for j in range(1,i+1):
        for a in ARMS:
            if (j,a)==(i,arm):
                continue
            d=round_dir(a,j)
            if not (d/'labels.pt').exists():
                continue
            m=read(d/'visits/manifest.json')
            assert all(m[k]==meta[k] for k in ('teacher_code','config','labels','names','caps'))
            past.append(load(d/'labels.pt'))
    labels=read(CACHE/'labels.json')
    model,db=g.Model('L'),g.train_images()
    expert=g.load_policy(CONFIG,'G32',root=Path('.'))
    opts=expert[1]
    assert (opts.direct,opts.saving,opts.world,opts.steps,opts.refresh,opts.max_passes)==(
            64,8,'gradient',32,8,4)
    for j,n in enumerate(names):
        path,ts=paths[n],times[n]
        f=root/'fit'/Path(n).with_suffix('.pt')
        base=dict(name=n,student=meta['student'],path=path,times=ts,cap=CAP)
        if f.exists():
            item=load(f)
            assert all(item[k]==v for k,v in base.items())
        else:
            item=dict(base,check=None,reused=0)
            cached=matching_labels(past,n,path)
            if any(t not in cached for t in ts):
                s0,_,h=g.prepare(model,db,n)
                init=load(CACHE/'fit'/f.name)
                assert s0.q.cpu().equal(init['y'][None].round())
                assert s0.core.cpu().bool().equal(init['roi'][None].bool())
                r0=g.estimated_bits(model.net,s0)[:,None]
            rows=[]
            for t in ts:
                if t in cached:
                    x,check=cached[t]
                    item['reused']+=1
                else:
                    q=g.update(s0.q,path[:t])
                    assert int(q.ne(s0.q).sum())==t
                    x=g.query(model.net,s0,q,h,r0,CAP-t,expert)
                    check=g.check_origin(x,load(SOFT/'fit'/f.name)) if t==0 else None
                if t==0:
                    item['check']=check
                rows.append(x)
            if ts:
                item.update({k:torch.stack([x[k] for x in rows]) for k in FIELDS})
            save(f,item)
        stats['reused']+=item['reused']
        if 0 in ts:
            ck=item['check']
            assert ck['support'] and ck['same'] and ck['max_abs']<.005
            stats['max_origin_error']=max(stats['max_origin_error'],ck['max_abs'])
        for k,t in enumerate(ts):
            stop=bool(item['stop'][k])
            ended=t==len(path)
            if ended:
                same=stop
            else:
                ix,d=path[t]
                same=not stop and ix%256*640+ix//256*2+int(d>0)==int(
                    item['ids'][k,item['logits'][k].argmax()])
            for key,v in dict(states=1,origins=t==0,stops=stop,sampled_stop=ended,matches=same,
                              matches_after_first=same and t>0,
                              off_path=sorted(path[:t])!=sorted(labels[n]['moves'][:t])).items():
                stats[key]+=int(v)
        if j==0 or (j+1)%32==0 or j+1==len(names):
            stamp('QUERY',root.parent.name,j+1,len(names),stats['states'],stats['selected'],
                  'reused',stats['reused'],'seconds',round(time.monotonic()-start,1))
    assert stats['states']==spec['selected']
    write(root/'complete.json',dict(totals={'fit':stats},manifest=digest(root/'manifest.json'),
          plan=digest(root/'plan.json'),seconds=time.monotonic()-start,
          peak_mib=torch.cuda.max_memory_allocated()/2**20))
    stamp('COLLECTED',root.parent.name,stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=list(ARMS))
    p.add_argument('round',type=int)
    a=p.parse_args()
    run(a.arm,a.round)
