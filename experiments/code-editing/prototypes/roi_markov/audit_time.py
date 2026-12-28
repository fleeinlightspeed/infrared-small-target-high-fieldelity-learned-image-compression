"""Check timing coverage against previously verified files and reconstruction counts."""
import json
import argparse
from statistics import mean
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'roi_policy_v1'))
from labels import digest,FROZEN_SHA


def run(root):
    t=json.loads((root/'timing.json').read_text())
    assert t['config']==FROZEN_SHA and t['student']==digest(root/'stop/chosen.pt')
    labels=json.loads((root/'encoded/labels.json').read_text())
    refs={(r['name'],r['method']):r['sha'] for r in json.loads((root/'holdRound_out/rows.json').read_text())}
    assert len(t['rows'])==64*4 and len({(r['name'],r['method']) for r in t['rows']})==256
    for r in t['rows']:
        n=r['name']; k=r['method']
        assert labels[n]['group']=='hold' and r['seconds']>0
        if k=='G32':
            assert r['sha']==labels[n]['teacher_sha']
            assert 1<=r['refresh']<=4 and 0<=r['reconstructions']-r['refresh']<=1
        else:
            assert r['sha']==refs[n,k]
            assert r['reconstructions']==r['refresh']==0
    for key in t['summary']:
        avg=mean(r['seconds'] for r in t['rows'] if r['method']==key)
        assert abs(t['summary'][key]['mean_ms']-1000*avg)<1.e-7
        print(key,round(avg*1000,2),'ms')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
