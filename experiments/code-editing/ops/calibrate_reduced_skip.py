"""Summarize the safety cost of skipping a final check, using only development rows."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def calibrate(folder):
    meta = json.loads((folder/'config.json').read_text())
    if meta['split'] not in ('hold','val'):
        raise ValueError('This diagnostic is restricted to development splits')
    methods = [j['name'] for j in meta['jobs'] if j['mode']=='initial' and 'refiner' in j]
    rows = json.loads((folder/'rows.json').read_text())
    base = {r['name']:r for r in rows if r['method']=='L'}
    candidates = []
    for row in rows:
        if row['method'] not in methods or 'estimated_change' not in row:
            continue
        b = base[row['name']]
        actual = (row['bg']+row['sse'])/(b['bg']+b['sse'])-1
        predicted = row['estimated_change']
        score = predicted+row['estimated_variance']
        candidates.append((row['method'],score,actual,row['reason']=='bytes'))
    for method in methods+['pooled']:
        group = [(s,y,over) for k,s,y,over in candidates if k==method or method=='pooled']
        for i in range(11):
            threshold = i*.001
            skipped = [y for s,y,over in group if s<threshold]
            rejected = [y for s,y,over in group if s>=threshold]
            yield dict(method=method,threshold=threshold,eligible=len(group),
                       checks_skipped=len(skipped),remaining_checks=len(rejected),
                       unsafe_without_checks=sum(y>.01 for _,y,_ in group),
                       unsafe_skipped=sum(y>.01 for y in skipped),
                       worst_skipped=max(skipped,default=None),
                       already_long=sum(over for s,y,over in group if s<threshold),
                       mean_change=mean(skipped) if skipped else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('table',type=Path)
    a=p.parse_args()
    rows=list(calibrate(a.folder))
    with a.table.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r['method']=='pooled':
            print('{threshold:.3f} {checks_skipped}/{eligible} {unsafe_skipped}/{unsafe_without_checks}'
                  .format(**r))
