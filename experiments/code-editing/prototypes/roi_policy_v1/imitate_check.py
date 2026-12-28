"""Autonomous sequence checks with equal budgets. Teacher actions only enter scoring."""
from collections import Counter
import argparse
from pathlib import Path
import json
import torch
from torch.nn import functional as F
from labels import groups
from policy import ROIPolicy, start
from train_bc import (VisualOnly, load_cache, load_first, initial, validation, prefix_arrays)


def agreement(moves,meta):
    rows=[]
    for guess,ref in zip(moves,meta):
        truth=[tuple(v) for v in ref['moves'][:len(guess)]]
        guess=[tuple(v) for v in guess]
        valid=[v for v in guess if v[0]>=0]
        pairs=list(zip(guess,truth))
        rows.append(dict(name=ref['name'],moves=len(truth),taken=len(valid),first=int(bool(pairs) and pairs[0][0]==pairs[0][1]),
                         first_cell=int(bool(pairs) and guess[0][0]>=0 and guess[0][0]%256==truth[0][0]%256),
                         ordered=sum(g==a for g,a in pairs),
                         cell=sum(g[0]>=0 and g[0]%256==a[0]%256 for g,a in pairs),
                         channel=sum(g[0]//256==a[0]//256 for g,a in pairs),
                         sign=sum(g[1]==a[1] for g,a in pairs),
                         overlap=len(set(valid)&set(truth)),
                         reversed=len({(p,-d) for p,d in valid}&set(truth)),
                         guess=valid))
    total={k:sum(r[k] for r in rows) for k in rows[0] if k not in ('name','guess')}
    total.update(images=len(rows))
    return dict(summary=total,per_image=rows)


def frequency_prior(train,d,budget):
    # A strong image-independent reference for channel and direction. Use the
    # most populated target cell from the predicted ROI for each image.
    counts=Counter((p//256,sign) for r in train for p,sign in r['moves'][:budget])
    top=[]
    for (c,sign),_ in counts.most_common():
        if c not in [i for i,_ in top]:top.append((c,sign))
        if len(top)==budget:break
    assert len(top)==budget
    cells=F.avg_pool2d(d['roi'].float(),16,16).flatten(1).argmax(1).tolist()
    return [[(ch*256+i,s) for ch,s in top] for i in cells]


@torch.no_grad()
def autonomous(model,inputs,steps,batch=16,zero=False):
    n=len(inputs['image'])
    out=[]
    for j in range(0,n,batch):
        ids=list(range(j,min(n,j+batch)))
        scene=initial(model,inputs,ids,zero)
        state=start(scene)
        moves=[]
        for _ in range(steps):
            v=model.step(scene,state,steps=steps)
            state=v.state
            moves.append(torch.stack(v.action,-1))
        out.extend(torch.stack(moves,dim=1).cpu().tolist())
    return out


@torch.no_grad()
def run(a):
    torch.set_num_threads(2)
    cfg=json.loads((a.run/'config.json').read_text())
    pilot=cfg['mode']=='visual_only_first_segment'
    g=groups(a.split)
    split=a.group
    loader=load_first if pilot else load_cache
    d,meta=loader(a.cache,g[split],split,a.device)
    if pilot:
        fit=json.loads((a.cache/'first8_fit.json').read_text())
        assert set(fit)==set(g['fit'])
        train=[{'moves':x} for x in fit.values()]
    else:
        train=[json.loads((a.cache/'fit'/Path(n).with_suffix('.json')).read_text()) for n in g['fit']]
    model=(VisualOnly if pilot else ROIPolicy)().to(a.device).eval()
    cap=8 if pilot else 32
    result={'mode':cfg['mode'],'cap':cap,'group':split}
    prior=agreement(frequency_prior(train,d,cap),meta)
    result['frequency']=prior
    print('frequency',prior['summary'],flush=True)
    for title,ckpt in [('untrained','epoch_000.pt'),('distilled','chosen.pt')]:
        weights=torch.load(a.run/ckpt,weights_only=True,map_location=a.device)
        model.load_state_dict(weights)
        guessed=autonomous(model,d,cap,zero=pilot)
        if pilot:
            # All unknown offsets are zeroed during free inference. Prove that
            # inserting stored reference offsets would have no effect.
            assert guessed==autonomous(model,d,cap,zero=False)
        perf=agreement(guessed,meta)
        perf['forced_metrics']=validation(model,d,prefix_arrays(meta,a.device),16,cap)
        result[title]=perf
        print(title,perf['summary'],flush=True)
    a.out.write_text(json.dumps(result,indent=1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--group',choices=['val','hold'],default='hold')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    run(p.parse_args())
