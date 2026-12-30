"""Reconstruct development-only model choices and freeze a portable encoding manifest."""
import argparse
import json
import math
from pathlib import Path

from audit_block_grpo import digest, load, write


PRIORITY=('A4','A3','A2','A1')
SERVER='r4-block-grpo-1228'


def pick(root,name):
    folder=root/name
    config=load(folder/'config.json')
    history=load(folder/'history.json')
    assert config['run']==name and config['epochs']==10 and len(history)==11
    assert config['one']==(name=='B1')
    assert config['supervised']==(name=='B3')
    hold=config['hold']
    assert len(hold)==len(set(hold))==64
    scores=[]
    for i,ep in enumerate(history):
        assert ep['epoch']==i
        rows=load(folder/f'hold-{i:02d}.json')
        assert [r['name'] for r in rows]==hold
        assert all(r['size']<=r['L_size'] and r['calls']==int(config['one']) for r in rows)
        gain=10*math.log10(sum(r['L_sse'] for r in rows)/sum(r['sse'] for r in rows))
        assert math.isclose(ep['validation']['gain'],gain,abs_tol=1.e-8)
        assert ep['digest']==digest(folder/ep['checkpoint'])
        scores.append(gain)
    chosen=max(range(1,11),key=lambda i:scores[i])
    deployment=max(range(11),key=lambda i:scores[i])
    assert deployment==load(folder/'best.json')['epoch']
    frozen=config['frozen']
    original=next(r for r in frozen if r['name']=='R4')
    job=dict(config['job'],name=name)
    ep=history[chosen]
    baseline=dict(job,name='B0' if config['one'] else 'A0',
                  actor=original['weights'],actor_sha256=original['weights_sha256'])
    job.update(actor=f"{SERVER}/{name}/{ep['checkpoint']}",actor_sha256=ep['digest'])
    if config['supervised']:
        assert digest(folder/ep['delta'])==ep['delta_sha256']
        job.update(refiner=f"{SERVER}/{name}/{ep['delta']}",refiner_sha256=ep['delta_sha256'])
    row=dict(name=name,arm=config['arm'],initial_dB=scores[0],chosen=chosen,selected_dB=scores[chosen],
             hold_difference=scores[chosen]-scores[0],epoch10_dB=scores[-1],include_zero_best=deployment,
             digest=ep['digest'])
    return row,job,config,baseline


def select(root,dest,*,phase='AB'):
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    jobs=[]
    anchor=None
    base=None
    epoch0=None
    for name in ('A1','A2','A3','A4'):
        row,job,config,original=pick(root,name)
        assert row['arm']==name
        if anchor is None:
            anchor=config
            base=original
            jobs.append(base)
        assert original==base
        for k in ('planned','hold','val','test_name_digest','schedule_digest','frozen','sources',
                    'seed','epochs','group','batch','lr','block','reward_weights','temperature'):
            assert config[k]==anchor[k]
        controls=load(root/name/'hold-00.json')
        h=[(r['name'],r['sha'],r['L_sha']) for r in controls]
        if epoch0 is None:
            epoch0=h
        assert h==epoch0
        rows.append(row)
        jobs.append(job)
    by_name={r['name']:r for r in rows}
    winner=max(PRIORITY,key=lambda name:by_name[name]['selected_dB'])
    if phase=='AB':
        for name in ('B1','B3'):
            row,job,config,original=pick(root,name)
            assert row['arm']==winner
            for k in ('planned','hold','val','test_name_digest','schedule_digest','frozen',
                        'seed','epochs','group','batch','lr','block','reward_weights'):
                assert config[k]==anchor[k]
            if name=='B1':
                jobs.append(original)
            else:
                assert original==base
            rows.append(row)
            jobs.append(job)
    manifest=dest/'jobs.json'
    manifest.write_text(json.dumps(jobs,indent=2)+'\n')
    write(dest/'selection.csv',rows)
    policy=dict(phase=phase,winner=winner,B2=winner,run_names=[j['name'] for j in jobs],
        hold=anchor['hold'],val=anchor['val'],test_name_digest=anchor['test_name_digest'],
        actor_choice='best hold GT gain among epochs 1..10, earliest tie; report epoch 0 separately',
        manifest_sha256=digest(manifest),template=anchor['frozen'])
    (dest/'selection.json').write_text(json.dumps(policy,indent=2)+'\n')
    print('Locked',phase,digest(manifest),'B2 =',winner)
    for r in rows:
        print(r['name'],'epoch',r['chosen'],'gain',round(r['selected_dB'],6),
              'change',round(r['hold_difference'],6),'with epoch 0',r['include_zero_best'])
    return policy


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--phase',choices=('A','AB'),default='AB')
    a=p.parse_args()
    select(a.root,a.out,phase=a.phase)
