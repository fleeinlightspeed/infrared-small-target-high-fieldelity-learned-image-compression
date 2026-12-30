"""Check the exported main scores and paired intervals directly against the delivered rows."""
from report import ROOT,read,compare,aligned,load,ratio
import csv,math
from functools import lru_cache
from collections import Counter

def records(p):
    with (ROOT/p).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
@lru_cache(maxsize=18)
def group(k,split):
    return load(k,split)
def check():
    pairs={(p['arm'],p['reference']):p for p in records('pairs.csv')}
    data={v['arm']:v for v in records('metrics.csv')}
    assert len(data)==len(records('metrics.csv')) and len(pairs)==len(records('pairs.csv'))
    paths=list((ROOT/'runs').glob('*/*/verified.json'))
    assert len(paths)==len(data)
    totals=Counter()
    for path in sorted(paths):
        item=read(path); m=item['metrics'];k=m['arm'];sp=m['split']
        assert k==path.parents[1].name and sp==path.parent.name
        a,z=group(k,sp)
        assert all(data[k][key]==str(v) for key,v in m.items()),k
        assert math.isclose(m['gain'],ratio(sum(i['sse'] for i in a),sum(i['sse'] for i in z)),abs_tol=1e-10)
        assert math.isclose(m['bg'],ratio(sum(i['bg'] for i in a),sum(i['bg'] for i in z)),abs_tol=1e-10)
        assert m['worse']==sum(i['sse']>j['sse'] for i,j in zip(z,a))
        assert m['byte_returns']==sum(i['reason']=='bytes' for i in z)
        assert m['bytes']==sum(f['size'] for f in z)
        assert all(i['size']<=j['size'] for i,j in zip(z,a))
        def summed_mse(x,limit):
            obj=[(p['id'],p['area'],p['sse']) for t in x for p in t['objects'] if p['area']<=limit]
            return [(i,n) for i,n,_ in obj],sum(s/n for _,n,s in obj)
        for tag,area in [('small',16),('instance',65536)]:
            ids0,e0=summed_mse(a,area); ids1,e1=summed_mse(z,area)
            assert ids0==ids1 and len(ids1)=={'hold':{'small':34,'instance':91},'test':{'small':368,'instance':945}}[sp][tag],(k,tag)
            assert abs(m[tag]-ratio(e0,e1))<1e-10,(k,tag,m[tag],ratio(e0,e1))
        totals[sp]+=1
        for ref,old in item['contrasts'].items():
            if ref=='L':base=a
            else:
                other,base=group(ref,sp);aligned(a,other,True)
            now=compare(base,z)
            row=pairs.pop((k,ref))
            assert row['split']==sp
            for key,v in now.items():
                assert math.isclose(v,old[key],abs_tol=1e-12,rel_tol=1e-12),(k,ref,key)
                assert float(row[key])==old[key],(k,ref,key)
            totals['contrasts']+=1
    assert not pairs
    print('matched all scores, comparisons, bootstrap and leave-one-out intervals',dict(totals))
if __name__=='__main__':check()

