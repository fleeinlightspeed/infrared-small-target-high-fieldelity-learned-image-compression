"""Condition final quality on pre-encoding mask overlap, using GT only for analysis."""
import argparse
from pathlib import Path

import numpy as np

from dynamic_controls import group,read
from verify_overnight import ROOT, RESULTS, load, sha, write_table


def by_image(folder,root):
    provenance=load(folder/'source.json')
    assert provenance['source']==sha((ROOT/'experiments/code-editing/ops/dynamic_overlap.py').read_bytes())
    assert provenance['table']==sha((folder/'overlap.csv').read_bytes())
    all_rows=read(folder/'overlap.csv')
    assert len(all_rows)==664+201+34
    for split in ('test','IRSTD-1K','SIRST'):
        table=root/split
        meta=load(table/'audit.json')
        p=provenance[split]
        assert p['config']==meta['sha256'] and p['images']==meta['images']
        assert p['rows']==meta['splits'][split]['files']['rows.json']
        if split!='test':
            assert p['hints']==meta['inputs']['hints.json'] and p['mask']==meta['inputs']['gt.zip']
        records=[r for r in all_rows if r['split']==split]
        cols=group(read(table/'details.csv'))
        instances=group(read(table/'instances.csv'))['L']
        assert [v['name'] for v in records]==meta['splits'][split]['names']
        assert sum(int(v['instances']) for v in records)==len(instances)
        assert sum(int(v['missed']) for v in records)==sum(v['missed']=='True' for v in instances)
        for i,r in enumerate(records):
            v={k:int(x) for k,x in r.items() if k not in ('split','name')}
            a,b,u,h=[v[k] for k in ('target','predicted','union','intersection')]
            assert 0<=h<=min(a,b) and u==a+b-h
            row=dict(**r,iou=h/u if a else None,recall=h/a if a else None)
            for k in ('L','S24','R2','R4'):
                raw=cols[k][i]
                assert r['name']==raw['name'] and r['target']==raw['target'] and r['predicted']==raw['predicted']
                row[k+'_sse']=float(raw['sse'])
                row[k+'_bg']=float(raw['bg'])
                row[k+'_bytes']=int(raw['size'])
                row[k+'_kept']=raw['sha']==cols['L'][i]['sha']
            yield row


def distribution(records,split):
    records=[r for r in records if r['split']==split]
    iou=np.array([v['iou'] if v['iou'] is not None else -1 for v in records])
    groups={'empty':iou<0,'zero':iou==0,'0-.25':(iou>0)&(iou<.25),
            '.25-.5':(.25<=iou)&(iou<.5),'.5-.75':(.5<=iou)&(iou<.75),'.75-1':iou>=.75}
    assert (np.stack(list(groups.values())).sum(0)==1).all()
    groups.update(low=(iou>=0)&(iou<.5),high=iou>=.5,positive=iou>=0,all=iou>=-1)
    for tag,mask in groups.items():
        if not mask.any():
            continue
        def vals(key):
            return np.array([float(v[key]) for v,m in zip(records,mask) if m])
        target,inter,union=[vals(k).sum() for k in ['target','intersection','union']]
        base=vals('L_sse')
        positive=vals('target')>0
        ix=np.random.default_rng(20261227).integers(0,int(mask.sum()),(5000,int(mask.sum())))
        before=base[ix].sum(1)
        valid=before>0
        for k in ('S24','R2','R4'):
            after=vals(k+'_sse')
            assert (vals(k+'_bytes')<=vals('L_bytes')).all()
            stats=dict(run=split,section=tag,method=k,images=int(mask.sum()),positive=int(positive.sum()),
                       target=int(target),micro_iou=inter/union if union else None,
                       micro_recall=inter/target if target else None,
                       better=int((after<base).sum()),equal=int(((after==base)&positive).sum()),
                       worse=int((after>base).sum()),returned=int(vals(k+'_kept').sum()),
                       bg=10*np.log10(vals('L_bg').sum()/vals(k+'_bg').sum()),
                       byte_delta=int((vals(k+'_bytes')-vals('L_bytes')).sum()))
            if target>0:
                samples=10*np.log10(before[valid]/after[ix].sum(1)[valid])
                stats['gain']=10*np.log10(base.sum()/after.sum())
                if positive.sum()>=2:
                    stats['lo'],stats['hi']=np.percentile(samples,[2.5,97.5])
            yield stats


def by_size(records,split):
    """Post-hoc joint bins. Area is per-image annotation union, in source pixels."""
    images = [r for r in records if r['split']==split and int(r['target'])>0]
    all_sse = sum(v['L_sse'] for v in images)
    groups = []
    for lo,hi,key in [(0,16,'1-16'),(16,64,'17-64'),(64,256,'65-256'),(256,2**32,'257+')]:
        part = [v for v in images if lo<int(v['target'])<=hi]
        for good in (False,True):
            items = [v for v in part if (v['iou']>=.5)==good]
            n = len(items)
            if not n:
                continue
            base = np.array([v['L_sse'] for v in items])
            sample = np.random.default_rng(20261227).integers(n,size=(5000,n))
            for method in ['S24','R2','R4']:
                after = np.array([v[method+'_sse'] for v in items])
                gain = 10*np.log10(base.sum()/after.sum())
                stats = dict(run=split,area=key,iou='high' if good else 'low',method=method,
                             images=n,pixels=sum(int(v['target']) for v in items),
                             objects=sum(int(v['instances']) for v in items),
                             missed=sum(int(v['missed']) for v in items),
                             better=int(sum(after<base)),worse=int(sum(after>base)),equal=int(sum(after==base)),
                             base_sse_pct=100*base.sum()/all_sse,remaining_sse_pct=100*after.sum()/all_sse,
                             gain=gain,lo=None,hi=None)
                if n>1:
                    values = 10*np.log10(base[sample].sum(1)/after[sample].sum(1))
                    stats['lo'],stats['hi'] = np.percentile(values,[2.5,97.5])
                groups.append(stats)
    for method in ['S24','R2','R4']:
        branches = [r for r in groups if r['method']==method]
        assert sum(r['images'] for r in branches)==len(images)
        np.testing.assert_allclose(sum(r['base_sse_pct'] for r in branches),100)
        np.testing.assert_allclose(sum(r['remaining_sse_pct'] for r in branches),
                                   sum(v[method+'_sse'] for v in images)*100/all_sse)
    return groups


def run(folder,root,out):
    records=list(by_image(folder,root))
    out.mkdir(exist_ok=True,parents=True)
    report=[]
    for split in ['test','IRSTD-1K','SIRST']:
        result=list(distribution(records,split))
        gains={r['method']:r for r in read(root/split/'contrasts.csv') if r['reference']=='L'}
        for row in result:
            if row['section']=='all':
                g=gains[row['method']]
                np.testing.assert_allclose([row['gain'],row['lo'],row['hi'],row['bg']],
                                           [float(g[k]) for k in ['gain','lo','hi','bg_gain']])
                assert row['worse']==int(g['worse'])
        print(split,[(r['section'],r['images'],r['worse'],round(r['gain'],3)) for r in result
                    if r['method']=='S24' and r['section'] in ('low','high','all')])
        report.extend(result)
    write_table(out/'support.csv',report)
    write_table(out/'by_image.csv',records)
    write_table(out/'joint.csv',[r for key in ('test','IRSTD-1K','SIRST') for r in by_size(records,key)])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    run(a.data,a.root,a.out or a.root/'support')
