"""Validate all 33 runtime budgets in both encoders on two non-test inputs."""
import argparse
from pathlib import Path

from dynamic_controls import group, read
from dynamic_timing import OPS, PACKAGE
from verify_overnight import RESULTS, load, sha, write_table


def audit(folder,root,out):
    record = load(folder/'steps.json')
    assert record['release']==PACKAGE
    assert record['script']==sha((OPS/'stepcheck_dynamic.py').read_bytes())
    assert record['loader']==sha((OPS/'check_dynamic_release.py').read_bytes())
    cases = {(r['method'],r['side'],r['empty'],r['steps'],r['fast']):r for r in record['tests']}
    assert len(cases)==len(record['tests'])==408
    rejected = []
    report = []
    for key,m in [('S24',1),('R2',2),('R4',4)]:
        for side,source in [(256,'preformal'),(512,'smoke512')]:
            frames = group(read(root/source/'details.csv'))
            base = frames['L'][0]
            for fast in (False,True):
                rejected.extend((key,side,fast,str(bad)) for bad in (-1,33,1.5,True))
            for empty in (False,True):
                for budget in ([32] if empty else range(33)):
                    first,last = [cases[key,side,empty,budget,fast] for fast in (False,True)]
                    assert first==dict(last,fast=False)
                    r = first
                    assert r['name']==base['name']
                    assert r['actor_calls']<=min(m,budget)
                    assert 0<=r['integer_edits']<=r['attempted']<=r['planned']<=r['decisions']<=budget
                    assert 0<r['bytes']<=r['baseline_bytes']
                    if empty or budget==0:
                        assert not r['actor_calls'] and not r['decisions'] and r['bytes']==r['baseline_bytes']
                    if not empty:
                        assert r['baseline_bytes']==int(base['size'])
                        anchor = ('L' if budget==0 else
                                  'S'+str(budget) if key=='S24' and budget in (8,16,24,32) else
                                  key if key in ('R2','R4') and budget==32 else None)
                        if anchor in frames:
                            frame = frames[anchor][0]
                            assert r['sha256']==frame['sha'] and r['luma_sha256']==frame['luma_sha']
                    assert len(r['sha256'])==len(r['luma_sha256'])==64
                    report.append({k:v for k,v in first.items() if k!='fast'})
    assert sorted(map(tuple,record['errors']))==sorted(rejected) and len(rejected)==48
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/'step_parity.csv',report)
    print('Checked',len(cases),'encoder outputs,',len(report),'byte-matched pairs,',
          len(rejected),'invalid inputs rejected')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    audit(a.folder,a.root,a.out or a.root/'timing')
