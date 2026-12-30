"""Pair the same development images at the same block across rollout methods."""
import argparse
import csv
import json
from pathlib import Path

from analyze_reduced import write


def compare(first,second,out):
    records = {}
    for folder in (first,second):
        check = json.loads((folder/'verification.json').read_text())
        assert check['split']=='hold' and check['packet_matches']==64*len(check['methods'])
        with (folder/'rounds.csv').open() as f:
            for row in csv.DictReader(f):
                key = row['method'],int(row['block'])
                d = records.setdefault(key,{})
                assert row['image'] not in d
                d[row['image']]=row
    result = []
    pairs = [('R4_joint_initial','R4_joint_initial_2'),
             ('R4_initial','R4_joint_initial'),
             ('R4_initial_2','R4_joint_initial_2'),
             ('R4_endpoints_2','R4_joint_endpoints_13')]
    for ref,candidate in pairs:
        for i in range(1,5):
            a,b = records[ref,i],records[candidate,i]
            shared = sorted(set(a)&set(b))
            assert all(a[n]['original_sse']==b[n]['original_sse'] for n in shared)
            denominator = sum(float(a[n]['original_sse']) for n in shared)
            row = dict(reference=ref,candidate=candidate,block=i,paired=len(shared))
            for k,d in [('ref',a),('new',b)]:
                for field in ['observation_error_sse','start_sse','end_sse','end_abs_error']:
                    row[k+'_'+field+'_ratio']=sum(float(d[n][field]) for n in shared)/denominator
                row[k+'_worse']=sum(int(d[n]['worse']) for n in shared)
            result.append(row)
    write(out,result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['first','second','out']:
        p.add_argument(name,type=Path)
    args=p.parse_args()
    compare(args.first,args.second,args.out)
