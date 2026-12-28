"""Align development repeats by image before averaging gains across training seeds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from verify_overnight import RESULTS,write_table


SEEDS = [1729,2718,3141]
TAGS = 'ABC'
LINEAR = ['linear','lin2718','lin3141']
ORIGINAL = ['align','seed2718','seed3141']


def series():
    for n in (16,24,32):
        yield 'distill'+str(n),'seeds',[x+'d'+str(n) for x in ORIGINAL],None
        yield 'log'+str(n),'seeds',[x+'g'+str(n) for x in ORIGINAL],'distill'+str(n)
        yield 'linear'+str(n),'linseeds',[x+str(n) for x in LINEAR],'log'+str(n)
    for r in (2,4):
        yield 'log_r'+str(r),'blocks3',[x+'r'+str(r) for x in ORIGINAL],'log32'
        yield 'linear_r'+str(r),'blocks3',[x+'r'+str(r) for x in LINEAR],'linear32'
    for tag,kind,ref in [('24','check','linear24'),('P24','projection','linear24'),
                         ('P32','project32','linear32'),('D24','detail','linear24')]:
        yield kind,'project3',[x+tag for x in TAGS],ref
    for tag,kind,ref in [('S1','spatial','linear24'),('S2','spatial_r2','linear_r2'),
                         ('S4','spatial_r4','linear_r4'),('P','spatial_p','spatial'),('D','spatial_d','spatial')]:
        yield kind,'space3',[x+tag for x in TAGS],ref
    for n in (128,64,96,112,256):
        yield 'keep'+str(n),'detail144',[x+str(n) for x in TAGS],'spatial'
    for r in (1,2,4):
        ref = 'spatial' if r==1 else 'spatial_r'+str(r)
        yield 'long_r'+str(r),'long3',[x+'M'+str(r) for x in TAGS],ref
    for r in (1,2,4):
        ref = 'spatial' if r==1 else 'spatial_r'+str(r)
        yield 'match_r'+str(r),'match3',[x+'N'+str(r) for x in TAGS],ref
    for tag,kind,ref in [('BC','flat_bc',None),('Flat','flat','flat_bc'),('Score','vary','flat'),
                         ('R4fix','flat_r4',None),('R4','vary_r4','flat_r4')]:
        yield kind,'flat32',[x+tag for x in TAGS],ref


def read(file):
    with file.open() as fp:
        return list(csv.DictReader(fp))


def summarize(root,out,partial=False):
    out.mkdir(exist_ok=True,parents=True)
    groups = json.loads((RESULTS/'seq32/split.json').read_text())
    names = groups['val']+groups['train'][583:]
    indices = np.random.default_rng(20261227).integers(0,len(names),(5000,len(names)))
    details,report,stored = [],[],{}
    baseline = None
    cache = {}
    for code,folder,labels,ref in series():
        src = root/folder
        if partial and not (src/'details.csv').exists():
            continue
        if folder not in cache:
            cache[folder] = {(r['method'],r['name']):r for r in read(src/'details.csv')}
        data = cache[folder]
        def column(key,field):
            return np.array([float(data[key,name][field]) for name in names])
        key = [data['L',name]['sha'] for name in names]
        if baseline is None:
            baseline = key
        assert baseline==key
        def total(field):
            return np.stack([column(k,field) for k in labels])
        v = total('sse')
        base = column('L','sse')
        diff = total('size')-column('L','size')
        assert diff.max()<=0
        gain = 10*np.log10(base.sum()/v.sum(1))
        bg = 10*np.log10(column('L','bg').sum()/total('bg').sum(1))
        draw = 10*np.log10(base[indices].sum(1)[None]/v[:,indices].sum(-1))
        keys = [tuple(data[k,n]['sha'] for n in names) for k in labels]
        if code in ('check','keep128','keep256','vary','vary_r4'):
            expect = {'check':'linear24','keep128':'spatial','keep256':'spatial_d','vary':'spatial','vary_r4':'spatial_r4'}[code]
            assert keys==stored[expect][2]
        fixed = stored[ref][:2] if ref else (np.zeros_like(gain),np.zeros_like(draw))
        delta = gain-fixed[0]
        boot = (draw-fixed[1]).mean(0)
        lo,hi = np.percentile(boot,[2.5,97.5])
        assert all(len(t)==len(names) for t in keys)
        for i,(seed,label) in enumerate(zip(SEEDS,labels)):
            details.append(dict(group=code,folder=folder,method=label,seed=seed,gain=gain[i],
                                bg=bg[i],bytes_delta=diff[i].sum(),edits=total('edits')[i].mean(),
                                reference=ref or 'L',change=delta[i]))
        report.append(dict(group=code,gain=gain.mean(),sd=gain.std(ddof=1),
                           gain1729=gain[0],gain2718=gain[1],gain3141=gain[2],
                           bg=bg.mean(),reference=ref or 'L',change=delta.mean(),
                           image_lo=lo,image_hi=hi,positive_seeds=int(sum(delta>0))))
        stored[code] = gain,draw,keys
    write_table(out/'by_seed.csv',details)
    write_table(out/'repeats.csv',report)
    print('Aligned',len(report),'sets of three policies on',len(names),'common images')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--partial',action='store_true')
    a = p.parse_args()
    summarize(a.root,a.out,a.partial)
