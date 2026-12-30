"""Summarize controls for random visit/reweighting experiments."""
from report import ROOT,read,save_csv,load
from check_legacy import hashfile
import sys
def record(path):
    m=read(path)
    folder=path.parent
    arm=folder.name
    score=read(folder/'hold/verified.json')['metrics']
    assert score['oversize']==0 and score['max_synth']==0
    assert m['action_epoch'] in [30,16]
    n=sum(r['match'] for r in m.get('epochs',[]))
    if m['mode']=='last':
        cfg=read(folder/'action_config.json')
        assert cfg['total_per_epoch']==13555 and cfg['epochs']==30
        assert len(m['epochs'])==31 and [e['epoch'] for e in m['epochs']]==list(range(31))
    if m['stop_epochs']==60:assert 'policy_exact' in m
    v=read(folder/'external.json')
    assert v['files'][v['weights']]==hashfile(folder/'chosen.pt')
    archived=ROOT/'assets/recovered/roi-random-grpo-1228/primary'/m["tag"]/'epochs'/('epoch_%03d.json'%m["action_epoch"])
    ref={x["name"]:x for x in read(archived)["rows"]}
    baseline,actual=load(arm,"hold")
    assert all(q["sha"]==ref[q["name"]]["base_sha"] for q in baseline)
    same=sum(q["sha"]==ref[q["name"]]["sha"] for q in actual)
    same_luma=sum(q["luma_sha"]==ref[q["name"]]["luma_sha"] for q in actual)
    return dict(arm=arm,head60_matches=same,head60_decoded=same_luma,tag=m['tag'],action_epoch=m['action_epoch'],stop_epochs=m['stop_epochs'],reran=m['mode']=='last',
            history_matching=n,n_checkpoints=len(m.get('epochs',[])),actor_same=m['actor_exact'],policy_same=m.get('policy_exact'),
            endpoint_sha=m['endpoint_hash'],total_s=m['total_s'],gain=score['gain'],L_worse=score['worse'],edits=score['edits'],
            byte_returns=score['byte_returns'],unchanged=score['L_equal'])
def check(arm):
    table=[]
    for path in sorted((ROOT/'runs').glob('*/comparison.json')):
        if 'action_epoch' not in read(path):continue
        table.append(record(path))
    save_csv(ROOT/'random_checked.csv',table)
    d=next(r for r in table if r['arm']==arm)
    print('matching the archived 60 epoch head',d['head60_matches'],'files',d['head60_decoded'],'decoded')
    print(arm,d['tag'],'exact epochs',d['history_matching'],'/',d['n_checkpoints'],'action',d['actor_same'],'stop',d['policy_same'],'fallback',d['byte_returns'])
if __name__=='__main__': check(sys.argv[1])
