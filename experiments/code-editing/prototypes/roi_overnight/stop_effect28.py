"""Effect of postponing or advancing a frozen policy's own stop by four edits.

Evaluation uses 80 validation images only. A fixed offset is imposed on every
image before measuring any endpoints. A different policy at a different cap
may choose different moves, so this is not an evaluation at cap=4 or cap=8.
"""
import argparse
from pathlib import Path
import numpy as np
from shared28 import digest,read,write
from compare28 import columns
from measure_fraction import write_csv,values,gain


def selected(doc):
    result={}
    for tag in doc['sha']:
        variants={-4:[],0:[],4:[]}
        for item in doc['records']:
            row=item['own'][tag]
            for delta,group in variants.items():
                proof=row['offsets'][str(delta)]
                n=proof['length']
                assert n==min(32,max(0,row['stop']+delta))
                y=row['at'][str(n)]
                base=row['at']['0']
                assert len(proof['trial_sha'])==64
                assert proof['fallback']==(proof['trial_bytes']>proof['base_bytes'])
                out=base if proof['fallback'] else y
                group.append(dict(name=item['name'],stop=row['stop'],attempt=n,
                                  effective=0 if proof['fallback'] else n,
                                  undecided=proof['trial_bytes']-proof['base_bytes'],
                                  accepted=min(proof['trial_bytes']-proof['base_bytes'],0),
                                  excess=proof['fallback'],sse=out['sse'],bg=out['bg'],
                                  trial_sse=y['sse'],base_sse=base['sse'],base_bg=base['bg']))
        result[tag]=variants
    return result


def offset_table(evidence,doc,out):
    result=[]
    assert len(doc['records'])==80
    for tag,variants in selected(doc).items():
        ref=variants[0]
        if tag=='P':
            frozen=read(evidence/'val_P.json')
        elif tag=='GRPO':
            pick=read(evidence/'grpo/selection.json')['best']
            frozen=read(evidence/'grpo'/pick['trial']/f"validation_{pick['block']:04d}.json")
            assert pick['sha']==doc['sha'][tag]
        else:
            pick=read(evidence/tag/'selection.json')
            frozen=read(evidence/tag/'epochs'/f"epoch_{pick['best']:03d}.json")
            assert pick['best_sha']==doc['sha'][tag]
        for a,b in zip(ref,frozen['rows']):
            assert a['name']==b['name'] and a['attempt']==b['attempted']
            assert a['effective']==b['edits'] and a['accepted']==b['size']-b['base_bytes']
            assert abs(a['sse']-b['sse'])<1.e-5 and abs(a['bg']-b['bg'])<1.e-4
        base=values(ref,'base_sse')
        current=values(ref,'sse')
        for delta,rows in variants.items():
            raw=values(rows,'trial_sse')
            actual=values(rows,'sse')
            result.append(dict(model=tag,offset=delta,images=len(rows),
                               full_step_count=sum(abs(r['attempt']-r['stop'])==abs(delta) for r in rows),
                               attempts=values(rows,'attempt').mean(),sent_edits=values(rows,'effective').mean(),
                               fallback=int(values(rows,'excess').sum()),
                               trial_bytes=int(values(rows,'undecided').sum()),
                               delta_bytes=int(values(rows,'accepted').sum()),
                               trial_gain_db=gain(base,raw),gain_db=gain(base,actual),
                               bg_db=gain(values(rows,'base_bg'),values(rows,'bg')),
                               trial_change=gain(values(ref,'trial_sse'),raw),
                               **columns('vs_stop_db',current,actual)))
    write_csv(out/'stop_offsets.csv',result)
    return result


def merge(files,output):
    """Join independently run chunks. Overlapping controls must match exactly."""
    doc=read(files[0])
    assert len(doc['records'])==80 and 'P' in doc['sha']
    for f in files[1:]:
        more=read(f)
        for k in ('cap','grid','starts','horizon','script'):
            assert more[k]==doc[k]
        assert len(more['records'])==80
        for name,sha in more['sha'].items():
            if name in doc['sha']:
                assert doc['sha'][name]==sha
            for a,b in zip(doc['records'],more['records']):
                assert a['name']==b['name']
                if name in a['own']:
                    assert a['own'][name]==b['own'][name]
                a['own'][name]=b['own'][name]
                for k,v in a['common'].items():
                    if name in v:
                        assert v[name]==b['common'][k][name]
                    v[name]=b['common'][k][name]
            doc['sha'][name]=sha
    doc['chunks']={p.name:digest(p) for p in files}
    write(output,doc)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    args=p.parse_args()
    merge(args.files,args.output)
