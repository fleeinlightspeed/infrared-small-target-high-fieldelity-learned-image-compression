"""Read-only end-to-end audit of a completed R4 GRPO archive. Standard library + NumPy."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

from analyze_block_anchors import study as anchor
from analyze_block_credit import study,common
from analyze_block_delivery import analyze as analyze_delivery
from analyze_block_selection import leave_out,fixed
from analyze_block_endpoints import report as endpoints
from analyze_block_time import run as profile
from analyze_block_stops import run as stop_study
from analyze_block_controls import run as actor_controls
from analyze_block_pipeline import pipeline
from analyze_block_ranking import run as ranks
from analyze_block_exploration import run as exploration
from analyze_block_objective import run as epoch_objectives
from audit_block_grpo import audit,load,write
from choose_block_grpo import select
from compare_block_repeats import compare
from report_block_grpo import run


def compare_csv(a,b):
    def read(path):
        with path.open(encoding='utf-8-sig',newline='') as f:
            return list(csv.reader(f))
    def same(u,v):
        if u==v:
            return True
        try:
            return math.isclose(float(u),float(v),rel_tol=1.e-8,abs_tol=1.e-9)
        except ValueError:
            return False
    left,right=read(a),read(b)
    assert left[0]==right[0]
    for j,(p,q) in enumerate(zip(left,right,strict=True)):
        for i,(u,v) in enumerate(zip(p,q,strict=True)):
            assert same(u,v),(a,j,left[0][i],u,v)


def verify_outputs(data,temporary):
    count=0
    for p in sorted(temporary.rglob('*')):
        if not p.is_file():
            continue
        expected=data/p.relative_to(temporary)
        assert expected.is_file(),expected
        if p.suffix=='.csv':
            compare_csv(p,expected)
        elif p.suffix=='.json':
            assert load(p)==load(expected),expected
        else:
            raise ValueError(p)
        count+=1
    print('Verified',count,'regenerated release tables and summaries')


def smoke(data):
    gpu=load(data/'smoke2Zero/check.json')
    e=load(data/'smokeEager/check.json')
    one=load(data/'smoke2One/check.json')
    assert gpu['greedy']==e['greedy']
    for s,expected in [(gpu,8),(e,8),(one,4)]:
        assert len(s['greedy'])==expected
        assert all(x['calls']==int(s['one']) for x in s['greedy'])
        assert all(len(x['sha'])==64 for x in s['greedy'])
        assert len(s['groups'])==2*expected and s['group']==8
        assert all(t['reward_error']<1.e-9 and t['accepted']<=t['trials']<=8 for t in s['groups'])
        assert all(t['old_logp_error']<.001 for t in s['updates'])
    print('GPU smoke checks:',(len(gpu['groups'])+len(one['groups']))*8,'graph suffixes')


def check_exit(data,label):
    path=data/(label+'.exit')
    assert path.read_text().strip()=='0',path
    assert (data/(label+'.log')).stat().st_size>0


def check_entry(data):
    for key in ['gpu-entry','cpu-entry']:
        path=data/'checks'/(key+'.jsonl')
        lines=[json.loads(line) for line in path.read_text().splitlines()]
        assert lines and len({r['method'] for r in lines})==len(lines)
        gpu=key.startswith('gpu')
        jobs=load(data/'chooseAB/jobs.json')
        if gpu:
            assert [r['method'] for r in lines]==[r['name'] for r in jobs]
        else:
            assert {'A0','B0'}<=set(r['method'] for r in lines)
        records={(r['method'],r['name']):r for r in load(data/'devAB/rows.json')}
        count=0
        for r in lines:
            assert r['fast']==gpu and r['device']==('cuda' if gpu else 'cpu')
            one=r['method'] in ('B0','B1')
            assert r['removed_g_s']!=one and r['results']
            for sample in r['results']:
                orig=records[r['method'],sample['name']]
                assert sample['same_as_dev']==(orig['sha']==sample['sha'])
                if gpu:
                    assert sample['same_as_dev']
                assert sample['empty_calls']==0 and sample['calls']==int(one)
                assert sample['independent_decode']
                count+=1
        print(key,count,'single-image checks + empty masks')


def rerun(data,tmp,*,phase):
    smoke(data)
    checks=tmp/'checks'
    audit(data/'pilot',checks/'pilot')
    reports={}
    labels=['A1','A2','A3','A4','B1','B3']
    if phase=='A':
        labels=labels[:4]
    elif phase=='progress':
        labels=['A1','A2','A4']
    if phase!='pilot':
        rows=[]
        for k in labels:
            check_exit(data,k)
            reports[k]=audit(data/k,checks/k)
            rows.extend(study(data/k,checks/k))
        write(checks/'credit-combined.csv',rows)
        common(data,labels,checks/'pre-update.json')
        leave_out(data,labels,checks)
        analyze_delivery(data,labels,checks)
        check_exit(data,"timing")
        profile(data,checks)
        epoch_objectives(data,labels,checks)
        check_exit(data,"pipeline")
        pipeline(data/"pipeline",tmp/"pipeline-report")
        ranks(data/"pipeline",tmp/"pipeline-report")
        exploration(data,labels,tmp)
        src=load(data/'A4/config.json')['sources']
        assert all(load(data/k/'config.json')['sources']==src for k in labels)
        if phase in ('A','AB'):
            lock=select(data,tmp/'chooseA',phase='A')
        if phase=='AB':
            full=select(data,tmp/'chooseAB',phase='AB')
            assert full['winner']==lock['winner'] and full['B2']==lock['winner']
            assert load(tmp/'chooseAB/jobs.json')[:5]==load(tmp/'chooseA/jobs.json')
            assert load(data/'B3/hold-00.json')[0]['sha']==load(data/'A4/hold-00.json')[0]['sha']
    runs=[('gatecheck','gate')]
    if phase in ('A','AB'):
        runs.append(('valA','chooseA'))
    if phase=='AB':
        runs.extend([('devAB','chooseAB'),('testAB','chooseAB')])
    for name,which in runs:
        check_exit(data,name)
        target=tmp/(name+'-report')
        run(data/name,data/which,target)
        fixed(data/name,data/which,target)
        endpoints(data/name,data/which,target)
    pairs=[('gatecheck','anchorPilot')]
    if phase=='AB':
        compare(data,checks)
        check_exit(data,"controls")
        actor_controls(data,tmp/"controls-report")
        check_exit(data,"stops")
        stop_study(data,tmp/"stops-report")
        pairs.append(('devAB','anchorAB'))
        check_entry(data)
        test_names=set(load(data/'testAB/config.json')['names'])
        folds=load(data/'A4/config.json')
        assert not set(folds['planned']+folds['hold']+folds['val'])&test_names
    for name,folder in pairs:
        check_exit(data,folder)
        anchor(data/name,data/folder,tmp/(folder+'-report'))
    verify_outputs(data,tmp)
    print('Total verified training groups:',sum(r['groups'] for r in reports.values()))
    print('All archived checks passed, phase',phase)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--phase',choices=['pilot','progress','A','AB'],default='AB')
    a=p.parse_args()
    with TemporaryDirectory() as folder:
        rerun(a.data,Path(folder),phase=a.phase)
