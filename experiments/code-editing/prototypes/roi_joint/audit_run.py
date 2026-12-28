"""CPU summary of archived student actions and the delivered packets."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(base,other):
    a=np.array([r['sse'] for r in base])
    b=np.array([r['sse'] for r in other])
    ix=np.random.default_rng(20261227).integers(0,len(a),(10000,len(a)))
    boot=10*np.log10(a[ix].sum(1)/b[ix].sum(1))
    return np.percentile(boot,[2.5,97.5])


def run(root,output):
    ref=load(root/'encoded/labels.json')
    exams=load(root/'diagnose.json')|load(root/'conv_diag.json')
    dirs={'T2':'main/T2','T4':'main/T4','Hard':'main/T0','Conv':'conv/T2'}
    count=0
    for tag,pth in dirs.items():
        folder=root/pth
        history=[json.loads(r) for r in (folder/'progress.jsonl').read_text().splitlines()]
        assert list(range(33))==[r['epoch'] for r in history]
        assert min(history[1:],key=lambda r:r['nll'])==load(folder/'chosen.json')
        assert exams[tag]['sha']==digest(folder/'chosen.pt')
        assert exams[tag]['all']['count']==1161
    output_rows=[]
    for split in ('val','hold'):
        for kind in ('pair2','rest','simple'):
            folder=root/(kind+'_'+split)
            cfg=load(folder/'config.json')
            for tag,key in cfg['weights'].items():
                assert key==exams[tag]['sha']
            names=cfg['names']
            assert set(names)=={k for k,v in ref.items() if v['group']==split}
            data={'L':{}}
            for r in load(folder/'rows.json'):
                n=r['name']
                m=r['method']
                f=folder/'frames'/(Path(n).stem+'_'+m+'.flx')
                assert f.read_bytes()[:4]==b'FLX1' and f.stat().st_size==r['size'] and digest(f)==r['sha']
                assert n not in data.setdefault(m,{})
                data[m][n]=r
                count+=1
                if m=='L':
                    assert r['sha']==ref[n]['original_sha']
                else:
                    base=data['L'][n]
                    assert r['size']<=base['size']
                    pts=r['action_list']
                    assert len(pts)==r['attempted']==len({p for p,d in pts})<=int(m.split('_')[1])
                    assert all(0<=p<81920 and abs(d)==1 for p,d in pts)
                    rejected=r['trial_bytes']>base['size']
                    assert rejected==(r['reason']=='bytes')
                    assert r['edits']==(0 if rejected else len(pts))
                    assert r['sha']==(base['sha'] if rejected else r['trial_sha'])
            stats=load(folder/'summary.json')
            base=[data['L'][n] for n in names]
            for tag in cfg['variants']:
                rows=[data[tag][n] for n in names]
                def delta(key,trial):
                    return 10*math.log10(sum(r[key] for r in base)/sum(r[trial] for r in rows))
                gain=delta('sse','sse')
                trial=delta('sse','trial_sse')
                assert abs(gain-stats[tag]['gain'])<1e-9 and abs(trial-stats[tag]['trial_gain'])<1e-9
                low,high=compare(base,rows)
                ordered=common=teacher=0
                for r in rows:
                    a=list(map(tuple,r['action_list']))
                    b=list(map(tuple,ref[r['name']]['moves']))
                    ordered+=sum(x==y for x,y in zip(a,b))
                    common+=len(set(a)&set(b))
                    teacher+=len(b)
                output_rows.append(dict(split=split,method=tag,gain_db=gain,low=low,high=high,
                    trial_db=trial,bg_db=delta('bg','bg'),bytes_delta=sum(r['size']-u['size'] for r,u in zip(rows,base)),
                    fallback=sum(r['reason']=='bytes' for r in rows),improved=stats[tag]['better'],
                    worse=stats[tag]['worse'],proposed=sum(r['attempted'] for r in rows),
                    sent=sum(r['edits'] for r in rows),g32_moves=teacher,matched_at_same_step=ordered,
                    matched_any_step=common))
    assert count==1840 and len(output_rows)==40
    ov=load(root/'overlap/rows.json')
    assert len(ov)==6*64
    for r in ov:
        if r['method']=='G32':
            assert r['sha']==ref[r['name']]['teacher_sha']
    with output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=output_rows[0].keys())
        w.writeheader()
        w.writerows(output_rows)
    print('Checked',count,'packet entries;',len(output_rows),'comparisons.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    run(a.root,a.output)
