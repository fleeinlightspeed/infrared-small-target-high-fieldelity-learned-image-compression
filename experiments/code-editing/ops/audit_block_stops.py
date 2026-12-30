"""Hold-only byte-feasible checkpoint ceilings. No action search, no changes to deployment."""
from pathlib import Path
import argparse
import json
from copy import copy

import torch

from action_bank import regions
from audit_block_grpo import close,load,digest
from base import Model,sha
from block_data import split
from dynamic_codec import make_scene
from eval_block_grpo import values
from pack import Coder
from policy_data import train_images,train_labels,label
from policy_metrics import check_frame
from search import luma


@torch.no_grad()
def run(a):
    cfg=load(a.dev/'config.json')
    frozen=a.dev/'rows.json'
    assert digest(frozen)==load(a.dev/'audit.json')['rows']
    assert cfg['split']=='dev' and cfg['names']==split()['hold']+split()['val']
    methods=[r['name'] for r in cfg['jobs']]
    table={(r['method'],r['name']):r for r in load(frozen)}
    model=Model('L')
    coder=Coder(model)
    db=train_images()
    labels=train_labels('overnight-1227/masks')
    names=split()['hold']
    results=[]
    count=0
    unique=0
    for i,n in enumerate(names):
        scene=make_scene(model,coder,*db.read([n]),reuse=True)
        initial=table['L',n]
        assert sha(scene.packet)==initial['sha']
        gt=label(labels,n)
        x=luma(scene.state.image)
        masks=regions(scene.state)
        cache={}
        for k in methods:
            row=table[k,n]
            stops=[dict(block=0,edits=0,sha=initial['sha'],size=initial['size'],sse=initial['sse'],
                        roi=initial['roi_sse'],verified=True)]
            for b in row['blocks']:
                if 'end_target' not in b:
                    continue
                key=tuple(tuple(v) for v in b['cumulative_edits'])
                if key not in cache:
                    q=scene.state.q.contiguous().clone()
                    ids,changes=zip(*key)
                    q.view(-1)[list(ids)]+=q.new_tensor(changes)
                    assert len(ids)==int(q.ne(scene.state.q).sum())
                    m,s,corr=model.net.tca(scene.h,q)
                    context=copy(scene.cache)
                    context.params=scene.cache.params.copy()
                    context.remember(q,m,s)
                    packet=context.encode(q)
                    # Independent entropy decoding confirms the reused integer
                    # point, including endpoints that will later be excluded.
                    rec=check_frame(coder,packet,q,scene.r)
                    target,roi=values(luma(rec)-x,gt,masks)
                    cache[key]=dict(edits=len(ids),sha=sha(packet),size=len(packet),
                                    sse=target,roi=roi,verified=True)
                    unique+=1
                stop=dict(cache[key],block=b['block'])
                close([stop['sse'],stop['roi']],[b['end_target'],b['end_roi']],.003)
                stops.append(stop)
                count+=1
            if row['trial_bytes']:
                trial,=[s for s in stops if s['edits']==row['attempted']]
                assert trial['size']==row['trial_bytes']
            sent,=[s for s in stops if s['edits']==row['edits']]
            assert row['sha']==sent['sha']
            close(row['sse'],sent['sse'],.003)
            results.append(dict(name=n,method=k,stops=stops,sent=sent['block']))
        if (i+1)%4==0:
            print('hold',i+1,'endpoints',count,'unique',unique,flush=True)
    result=dict(source=digest(Path(__file__)),frozen=digest(frozen),names=names,methods=methods,
                checked=count,distinct=unique,records=results)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'stops.json').write_text(json.dumps(result,allow_nan=False))
    print('All held endpoints independently decoded:',unique,'unique among',count)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    run(p.parse_args())
