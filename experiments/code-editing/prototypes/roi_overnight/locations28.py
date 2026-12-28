"""Where the actor spends its edits, measured on the 80 validation images.

The teacher column compares with its stored final edits, independent of order.
The signed-action score here is not accuracy on one-step G32 queries. Neither
teacher actions nor target annotations are used for student inference.
"""
from collections import Counter
from pathlib import Path
import numpy as np
from shared28 import read,load,digest
from markov import Inputs,rate_features
from policy import regions
from measure_fraction import write_csv


def facts(root):
    labels=read(root/'reference/labels.json')
    metadata={}
    for item in read(root/'val_P.json')['rows']:
        n=item['name']
        label=labels[n]
        assert label['group'] in ('val','hold')
        file=root/'encoded'/label['group']/Path(n).with_suffix('.pt')
        assert digest(file)==label['cache_sha']
        d=load(file)
        y=d['y'][None]
        state=Inputs(d['image'][None],d['roi'][None],y,y.round(),d['mu'][None],d['sigma'][None])
        core,near=regions(state.roi)
        lin,sym=rate_features(state)[0].flatten(1).numpy()
        metadata[n]=(core.flatten().numpy(),near.flatten().numpy(),lin,sym,
                     [tuple(m) for m in label['moves']])
    return metadata


def item_count(meta,name,moves):
    core,near,lin,sym,teach=meta[name]
    truth=set(teach)
    indexes=dict(teach)
    a=[tuple(z) for z in moves]
    assert len(set(i for i,d in a))==len(a)
    result=Counter(images=1,actions=len(a),nonempty=int(bool(a)),teacher=len(teach))
    result['matched_first']=int(bool(a) and bool(teach) and a[0]==teach[0])
    result['first_in_teacher']=int(bool(a) and a[0] in truth)
    for idx,d in a:
        assert 0<=idx<len(lin) and abs(d)==1
        location=idx%256
        bits=float(sym[idx]+d*lin[idx])
        key='core' if core[location] else 'halo' if near[location] else 'outer'
        result[key]+=1
        result[key+'_cheaper']+=int(bits<0)
        result[key+'_bits']+=bits
        result['in_teacher']+=int((idx,d) in truth)
        result['reversed']+=int(idx in indexes and indexes[idx]!=d)
    return result


def summarize(root,tags,out,late=None,rl=False):
    inputs=facts(root)
    groups={'P':read(root/'val_P.json')['rows']}
    for tag in tags:
        e=read(root/tag/'selection.json')['best']
        groups[tag]=read(root/tag/'epochs'/f'epoch_{e:03d}.json')['rows']
    if rl:
        pick=read(root/'grpo/selection.json')['best']
        groups['GRPO']=read(root/'grpo'/pick['trial']/f"validation_{pick['block']:04d}.json")['rows']
    results=[]
    def aggregate(tag,stage,d):
        assert len(d)==80
        combined=Counter()
        for n,moves in d.items():
            combined.update(item_count(inputs,n,moves))
        a=combined['actions']
        def frac(k,total):
            return float(combined[k]/total) if total else None
        record=dict(model=tag,mode=stage,images=80,nonempty=combined['nonempty'],edits=a,
                    core=combined['core'],halo=combined['halo'],outer=combined['outer'],
                    outer_cheaper=combined['outer_cheaper'],core_bits=combined['core_bits'],
                    halo_bits=combined['halo_bits'],outer_bits=combined['outer_bits'],
                    first_exact=combined['matched_first'],first_anywhere=combined['first_in_teacher'],
                    same_signed=combined['in_teacher'],opposite=combined['reversed'],
                    share_in_neighborhood=1.-frac('outer',a) if a else None,
                    share_cost_reducing_outside=frac('outer_cheaper',combined['outer']),
                    same_signed_share=frac('in_teacher',a))
        assert combined['core']+combined['halo']+combined['outer']==a
        results.append(record)
    aggregate('G32','demonstrations',{k:v[-1] for k,v in inputs.items()})
    for tag,rows in groups.items():
        assert [r['name'] for r in rows]==list(inputs)
        aggregate(tag,'attempted',{r['name']:r['action_list'] for r in rows})
        aggregate(tag,'accepted',{r['name']:r['action_list'][:r['edits']] for r in rows})
    if late:
        for tag in late['sha']:
            for k in (0,16):
                aggregate(tag,f'force_{k+1}-{k+16}',{v['name']:v['own'][tag]['path'][k:k+16]
                                                   for v in late['records']})
    write_csv(out/'action_locations.csv',results)
    return results
