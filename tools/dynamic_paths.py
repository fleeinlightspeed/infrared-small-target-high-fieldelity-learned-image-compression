"""Cross-check refreshed action traces against all delivered development frames."""
import argparse
from pathlib import Path
import numpy as np

from verify_overnight import load, write_table


def report(root,out,diagnostics=None):
    diagnostics = diagnostics or root/'diagnose'
    out.mkdir(exist_ok=True,parents=True)
    methods = {'S24':('blocks','S24'),'L24':('reward','linear24'),
               'R2':('blocks','R2'),'R4l':('blocks','R4l')}
    lookup = {}
    for key,(run,tag) in methods.items():
        lookup[key] = {r['name']:r for split in ('val','hold')
                       for r in load(root/run/split/'rows.json') if r['method']==tag}
        assert len(lookup[key])==80
    paths = load(diagnostics/'overlap.json')
    rows = []
    assert len(paths)==len(set((x['name'],x['method']) for x in paths))==320
    for item in paths:
        k,name,log = item['method'],item['name'],item['log']
        ref = lookup[k][name]
        assert ref['sha']==item['sha'] and ref['reason']==item['reason']
        assert sum(t['transmitted'] for t in log)==ref['edits']
        assert len(log)==len(set(t['position'] for t in log))
        rows.extend(dict(method=k,name=name,**t) for t in log)
    write_table(out/'edits.csv',rows)
    stats = []
    for k in methods:
        changed = [r for r in rows if r['method']==k and r['transmitted']]
        later = [r for r in changed if r['segment']>1]
        misses = [r for r in later if not r['initial']]
        flipped = [r for r in later if r['initial'] and not r['same_sign']]
        stats.append(dict(method=k,edits=len(changed),first=len(changed)-len(later),later=len(later),
                          new_position=len(misses),opposite=len(flipped),saving_new=sum(r['saving'] for r in misses),
                          new_files=len(set(r['name'] for r in misses)),
                          missing_action_pct=100*(len(misses)+len(flipped))/len(later) if later else None))
        print(k,'later',len(later),'new',len(misses),'opposite',len(flipped))
    write_table(out/'coverage.csv',stats)
    detail = load(diagnostics/'discrepancy.json')
    assert len(detail)==len(set((r['name'],r['method']) for r in detail))==128
    check = []
    for r in detail:
        ref = lookup[r['method']][r['name']]
        assert r['size']==(ref['trial_bytes'] or ref['size'])
        if r['count'] and ref['reason']!='stop':
            assert r['count']==ref['attempted']
    for k in ('S24','L24'):
        data = [x for x in detail if x['method']==k]
        def col(field):
            return np.array([x[field] for x in data])
        base,after,approx = col('base'),col('true'),col('approx')
        db = 10*np.log10(np.maximum(1.e-7,approx)/np.maximum(1.e-7,after))
        bit = np.abs(col('bits')-col('proxy_bits'))
        result = dict(method=k,images=len(data),pooled_predicted=10*np.log10(base.sum()/approx.sum()),
                      pooled_measured=10*np.log10(base.sum()/after.sum()),median_ae=np.median(np.abs(db)),
                      mean_ae=np.mean(np.abs(db)),p95_ae=np.percentile(np.abs(db),95),mean_abs_bits=bit.mean(),
                      p95_bits=np.percentile(bit,95),opposite_gain=int(((after-base)*(approx-base)<0).sum()))
        check.append(result)
        print(k,'median absolute gap',round(result['median_ae'],4),'p95',round(result['p95_ae'],4))
    write_table(out/'errors.csv',detail)
    write_table(out/'gap.csv',check)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    report(a.root,a.out)
