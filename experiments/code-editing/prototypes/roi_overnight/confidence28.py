"""Entropy of a DAgger student's ordered scores on fixed validation prefixes.

No samples, decoding, RL or updates. A softmax calculation on saved greedy
states estimates how much a chosen temperature would perturb a single edit.
This is descriptive and cannot predict the return of whole stochastic paths.
"""
from pathlib import Path
import argparse
import torch
import numpy as np
from shared28 import read,load,digest,fix_precision,scene_input,from_checkpoint,stamp
from measure_fraction import write_csv

TEMPERATURES=(.04,.075,.10,.15,.20,.30,1.)
STOPS=(.12,.24,.50,1.)


@torch.no_grad()
def probe(root,tag,first_only=False):
    if tag=='P':
        file=root/'reference/P.pt'
        doc=read(root/'val_P.json')
    else:
        d=root/tag
        pick=read(d/'selection.json')
        file=d/'policy'/f"epoch_{pick['best']:03d}.pt"
        assert digest(file)==pick['best_sha']
        doc=read(d/'epochs'/f"epoch_{pick['best']:03d}.json")
    net=from_checkpoint(file)
    label=read(root/'reference/labels.json')
    records=[]
    for row in doc['rows']:
        key=row['name']
        meta=label[key]
        cache=root/'encoded'/meta['group']/Path(key).with_suffix('.pt')
        assert digest(cache)==meta['cache_sha']
        example=load(cache)
        sc=net.prepare(scene_input({k:v[None] for k,v in example.items()},[0]))
        path=row['action_list']
        for t in ([0] if first_only else sorted(set([0,4,8,16,len(path)]))):
            if t>len(path) or t>=32:
                continue
            q=sc.q0.contiguous().clone()
            for i,d in path[:t]:
                q.view(-1)[i]+=d
            pred=net.predict(sc,q,32)
            raw=pred.logits.flatten()
            stopped=(t==len(path))
            greedy=raw.argmax().item()
            expected=None
            if not stopped:
                i,d=path[t]
                expected=i%256*640+i//256*2+int(d>0)
            index_match=(stopped and pred.stop.item()>=0) or (pred.stop.item()<0 and expected==greedy)
            if not index_match:
                continue
            margin=raw.topk(2).values.diff().neg().item()
            scaled=(raw-raw.max())[None,:]/torch.tensor(TEMPERATURES)[:,None]
            p=scaled.softmax(-1).double()
            entropy=-torch.xlogy(p,p).sum(-1)
            top=p[:,greedy]
            # Expected number of distinct choices in 6 IID signed draws,
            # conditional on all 6 draws first deciding to continue.
            count=(1.-(1.-p)**6).sum(-1)
            ps=(pred.stop.double()/torch.tensor(STOPS,dtype=torch.double)).sigmoid()
            for j,T in enumerate(TEMPERATURES):
                records.append(dict(model=tag,name=key,depth=t,stop=stopped,margin=margin,
                       temperature=T,peak=top[j].item(),entropy=entropy[j].item(),
                       effective_count=entropy[j].exp().item(),distinct_six=count[j].item(),
                       **{'stop_at_'+str(x):ps[k].item() for k,x in enumerate(STOPS)}))
    return records


def summary(records):
    groups=[]
    for tag in dict.fromkeys(x['model'] for x in records):
        for label in ('first','ongoing','stop'):
            for T in TEMPERATURES:
                r=[x for x in records if x['model']==tag and x['temperature']==T and (
                    x['stop'] if label=='stop' else (not x['stop'] and ((x['depth']==0)==(label=='first'))))]
                if not r:
                    continue
                a=lambda k:np.asarray([v[k] for v in r])
                groups.append(dict(model=tag,stage=label,temperature=T,n=len(r),
                    median_peak=np.median(a('peak')),mean_peak=np.mean(a('peak')),
                    median_choices=np.median(a('effective_count')),
                    mean_distinct=np.mean(a('distinct_six')),median_margin=np.median(a('margin')),
                    **{'mean_stop_'+str(x):np.mean(a('stop_at_'+str(x))) for x in STOPS}))
    return groups


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('evidence',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('tags',nargs='+')
    ap.add_argument('--first-only',action='store_true')
    a=ap.parse_args()
    fix_precision()
    collected=[]
    a.out.mkdir(exist_ok=True,parents=True)
    for tag in a.tags:
        more=probe(a.evidence,tag,a.first_only)
        stamp('ACTION_DISTRIBUTION',tag,len(more))
        collected.extend(more)
    write_csv(a.out/'temperatures.csv',summary(collected))
    write_csv(a.out/'logits_by_prefix.csv',collected)
