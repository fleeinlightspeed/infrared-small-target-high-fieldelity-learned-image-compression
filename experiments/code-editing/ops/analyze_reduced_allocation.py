"""Same-call random allocation using real archived packets, no tuning on test labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_reduced import write
from report_reduced import combine


def compare(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    jobs={}
    table={}
    for tag in ['roi','sparse','stable']:
        source=root/(tag+'664')
        selection=json.loads((root/(tag+'choice')/'selection.json').read_text())
        current=combine([source])
        if table:
            assert list(current['L'])==list(table['L'])
            assert all(current['L'][n]['sha']==table['L'][n]['sha'] for n in table['L'])
        table.update(current)
        for j in json.loads((source/'config.json').read_text())['jobs']:
            if j['observation']!='adaptive':
                continue
            if j['policy']=='R4' and tag!='stable':
                continue
            jobs[j['name']]=selection['selected'][j['name']]
    assert len(jobs)==6
    names=list(table['L'])
    n=len(names)
    assert n==664
    # The first k positions of each permutation constitute a uniform random
    # size-k subset. Reuse the same orderings across all k and both endpoints.
    repeats=20000
    seed=122831
    generator=np.random.Generator(np.random.PCG64(seed))
    orders=np.stack([generator.permutation(n).astype(np.int16) for _ in range(repeats)])
    assert np.all(np.sort(orders,axis=1)==np.arange(n))
    def series(group):
        rows=[table[group][name] for name in names]
        return np.array([[r['sse'],sum(obj['sse']/obj['area'] for obj in r['objects']
                              if obj['area']<=16)] for r in rows],dtype=np.float64)
    base=series('L')
    small_counts=np.array([sum(o['area']<=16 for o in table['L'][name]['objects']) for name in names])
    assert small_counts.sum()==368
    lines=[]
    for key,selection in sorted(jobs.items()):
        zero,one=selection['zero'],selection['initial']
        use=np.array([table[key][x]['branch']=='initial' for x in names])
        assert all(table[zero][x]['reconstructions']==0 and table[one][x]['reconstructions']==1 for x in names)
        for name,flag in zip(names,use):
            result=table[key][name]
            assert result['reconstructions']==int(flag)
            assert (result['difficulty']>=selection['cut'])==flag
            assert result['sha']==table[one if flag else zero][name]['sha']
        calls=int(use.sum())
        assert 0<calls<n
        initial,measured,actual=series(zero),series(one),series(key)
        assert np.array_equal(np.where(use[:,None],measured,initial),actual)
        for j,endpoint in enumerate(('target','small')):
            old=initial[:,j]
            reduction=old-measured[:,j]
            realized=actual[:,j].sum()
            random_sse=old.sum()-reduction[orders[:,:calls]].sum(axis=1)
            assert random_sse.min()>0
            lsum=base[:,j].sum()
            achieved=10*np.log10(lsum/realized)
            random_gains=10*np.log10(lsum/random_sse)
            low,med,high=np.percentile(random_gains,[2.5,50,97.5])
            expected=old.sum()-(calls/n)*reduction.sum()
            gain_of_expectation=10*np.log10(lsum/expected)
            saved=(old.sum()-realized)/reduction.sum()
            lines.append(dict(method=key,metric=endpoint,zero=zero,one=one,calls=calls,
                fraction=calls/n,small_in_measured_images=int(small_counts[use].sum()),
                L_sse_fraction_in_measured=base[use,j].sum()/lsum,
                zero_sse_fraction_in_measured=old[use].sum()/old.sum(),
                fraction_of_zero_to_one_reduction=saved,
                gain_dB=achieved,random_expected_sse_gain_dB=gain_of_expectation,
                difference_vs_expected_dB=achieved-gain_of_expectation,
                random_2_5_dB=low,random_median_dB=med,random_97_5_dB=high,
                random_at_least_actual=int((random_gains>=achieved).sum()),draws=repeats,seed=seed))
    write(dest/'allocation.csv',lines)
    print('Allocation replay:',len(jobs),'policies,',repeats,'permutations on',len(names),'files per branch')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    compare(a.root,a.out)
