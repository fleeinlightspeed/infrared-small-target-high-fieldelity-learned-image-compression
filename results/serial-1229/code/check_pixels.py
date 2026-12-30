"""Regroup pixel identities and link partitions to the available run manifests."""
from collections import defaultdict,Counter
from report import ROOT,read
def run():
    rows=read(ROOT/'runs/K03/frame_fingerprints.json')
    result=read(ROOT/'runs/K03/partition_summary.json')
    assert Counter(q['part'] for q in rows)==dict(fit=583,hold=64,test=664,val=16)
    assert len({q['name'] for q in rows})==1327
    data=read(ROOT/'assets/training_ids.json')
    assert data['split_sha']==read(ROOT/'reward_pair_D04_D06.json')['split']
    for key in ('fit','hold'):
        v=data[key]
        assert [q['name'] for q in rows if q['part']==key]==v
    ref=read(ROOT/'runs/E01/test/config.json')['names']
    assert [q['name'] for q in rows if q['part']=='test']==ref
    for key in ['rgb','d4']:
        table=defaultdict(list)
        for q in rows:
            assert len(q[key])==64
            table[q[key]].append([q['part'],q['name']])
        repeat=[s for s in table.values() if len(s)>1]
        cross=[s for s in repeat if len(set(k for k,n in s))>1]
        assert result[key]==dict(unique=len(table),groups=repeat,between=cross)
        print(key,len(table),'unique, groups crossing split',len(cross),'cross-test',sum(any(p=='test' for p,n in v) for v in cross))
if __name__=='__main__':run()
