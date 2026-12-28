"""CPU checks on the exported DAgger evidence. No live FTIC installation needed."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import torch

from shared28 import P_SHA, CAP, EPOCHS, read, load, digest, write, stamp, fix_precision
from protocol28 import ARCH, POLICY, EXTRA, DEMO, PER_EPOCH, QUERY, policy_path
from markov import build, from_checkpoint
from actor28 import parameter_hash
from measure_fraction import (metrics, verify_folder, compare_recorded, values, interval,
                              gain, write_csv)


def assert_state(x,y):
    assert x.keys()==y.keys()
    for k in x:
        assert torch.equal(x[k],y[k]),k


def visits(root,ref):
    folder=root/'visits'
    status=read(folder/'complete.json')
    assert status['manifest']==digest(folder/'manifest.json') and status['plan']==digest(folder/'plan.json')
    m=read(folder/'manifest.json')
    p=read(folder/'plan.json')
    stats=status['totals']['fit']
    arm,i=root.name[0],int(root.name[1:])
    if i==1:
        student=P_SHA
    else:
        previous=root.parent/f'{arm}{i-1:02d}'
        student=read(previous/'selection.json')['best_sha']
    assert student==p['student']==m['student']
    assert m['seed']==p['seed']==20100+i
    assert m['groups']==['fit'] and m['names']==list(p['paths']) and m['labels']==digest(ref)
    demo=read(ref)
    assert set(m['names'])=={n for n in demo if demo[n]['group']=='fit' and demo[n]['moves']}
    n_ignore={'C':563,'N':0,'M':282}[arm]
    ignore=set(p.get('ignore',m['names']))
    if arm=='M':
        assert ignore==set(random.Random(p['seed']+91000).sample(m['names'],282))
    assert len(ignore)==n_ignore
    labels=load(root/'labels.pt')
    rows=[]
    pop=0
    for name in m['names']:
        a=labels[name]
        path=a['path']
        normal=p['normal_stops'][name]
        assert a['group']=='fit' and a['name']==name and a['student']==student
        assert len(path)==(CAP if name in ignore else normal) and a['cap']==CAP
        assert path==p['paths'][name] and len({k for k,d in path})==len(path)
        assert all(abs(d)==1 and 0<=k<81920 for k,d in path)
        assert a['times']==p['times'][name]==sorted(set(a['times']))
        pop+=min(len(path)+1,CAP)
        for j,t in enumerate(a['times']):
            assert 0<=t<min(len(path)+1,CAP)
            z=a['logits'][j]
            ids=a['ids'][j]
            stop=bool(a['stop'][j])
            assert stop==bool(a['stop_logit'][j]>=z.max())
            active=ids[z.isfinite()].long()
            pos=(active%640//2)*256+active//640
            assert len(pos.unique())==len(pos) and 0<=int(pos.min()) and int(pos.max())<81920
            assert not {k for k,d in path[:t]}.intersection(pos.tolist())
            same=stop
            if t<len(path):
                k,d=path[t]
                same=(not stop) and int(ids[z.argmax()])==k%256*640+k//256*2+int(d>0)
            rows.append(dict(t=t,late=t>=16,stop=stop,natural_end=t==normal,beyond=t>normal,
                             agrees=same,off=sorted(path[:t])!=sorted(demo[name]['moves'][:t])))
    assert pop==p['visited']==stats['visited']
    assert len(rows)==p['selected']==stats['selected']==stats['states']==min(pop,QUERY)
    for k,key in [('late','late'),('stop','stops'),('beyond','beyond_natural'),
                  ('agrees','matches'),('off','off_path')]:
        assert sum(r[k] for r in rows)==stats[key]
    return rows


def actions(root,ref,pfile):
    arm,i=root.name[0],int(root.name[1:])
    follows='M' if arm=='W' else arm
    folders=[root.parent/f'{follows}{k:02d}' for k in range(1,i+1)]
    cfg=read(root/'action/config.json')
    status=read(root/'action.done.json')
    assert cfg['round']==i and cfg['arm']==arm and cfg['epochs']==EPOCHS
    assert cfg['seed']==20300+i and cfg['arch']==ARCH
    assert cfg['kernel_source']=='5a63dce6af246d6fd41c368ae9442cfa1a8c49874df026ac0dc0d0595f385637'
    assert cfg['demos']==DEMO and cfg['student_per_epoch']==EXTRA and cfg['ratio']==.20
    assert cfg['total_per_epoch']==PER_EPOCH and 5*EXTRA==PER_EPOCH
    assert cfg['visits']==[digest(d/'visits/manifest.json') for d in folders]
    assert cfg['rollout_student']==read(folders[-1]/'visits/manifest.json')['student']
    assert digest(pfile)==P_SHA
    kernel=load(pfile)['weights']['base.kernel']
    torch.manual_seed(cfg['seed'])
    fresh=build(ARCH)
    fresh.kernel.copy_(kernel)
    if arm=='W':
        expected=pfile if i==1 else policy_path(folders[-2],read(folders[-2]/'selection.json')['best'])
        assert digest(expected)==cfg['start']==cfg['rollout_student']
        fresh.load_state_dict(from_checkpoint(expected).base.state_dict())
        match=read(folders[-1]/'action/config.json')
        for k in ('seed','lr','batch','share','epochs','visits','names','demos','temperature','mass'):
            assert match[k]==cfg[k]
    else:
        assert cfg['start'] is None
    assert parameter_hash(fresh)==cfg['init_trainable_sha']==status['init']
    pool=[r for d in folders for r in visits(d,ref)]
    assert len(pool)==cfg['aggregated']
    counted=[0]*len(pool)
    cumulative=0
    epochs=[]
    for e in range(EPOCHS+1):
        file=root/'action'/f'epoch_{e:03d}.pt'
        item=load(file)
        assert digest(file)==status['hashes'][e]==read(file.with_suffix('.json'))['sha']
        assert item['epoch']==e and item['arch']==ARCH and torch.equal(kernel,item['weights']['kernel'])
        assert dict(item['stats'],sha=digest(file))==read(file.with_suffix('.json'))
        if not e:
            assert_state(item['weights'],fresh.state_dict())
            assert not item['optimizer']['state']
            continue
        s=item['stats']
        if arm=='W':
            reference=load(folders[-1]/'action'/file.name)
            assert reference['visit_indices']==item['visit_indices']
            for k in ('lr','steps','stops','late','seen'):
                assert s[k]==reference['stats'][k]
        assert s['hash']==parameter_hash(from_checkpoint(file))
        assert s['seen']==PER_EPOCH and s['visits']==EXTRA and s['demos']==DEMO
        cumulative+=s['steps']
        assert all(int(v['step'])==cumulative for v in item['optimizer']['state'].values())
        rng=random.Random(1000*cfg['seed']+e)
        ids=rng.sample(range(len(pool)),min(len(pool),EXTRA))
        if len(ids)<EXTRA:
            ids.extend(rng.choices(range(len(pool)),k=EXTRA-len(ids)))
        assert [v+DEMO for v in ids]==item['visit_indices'] and len(set(ids))==s['distinct']
        for k in ids:
            counted[k]+=1
        assert s['late']==sum(pool[k]['late'] for k in ids)
        assert s['stops']==sum(pool[k]['stop'] for k in ids)
        epochs.append(dict(group=root.name,epoch=e,updates=s['steps'],seen=s['seen'],demos=DEMO,
                           visits=EXTRA,train_loss=s['train_loss'],train_nll=s['train_nll'],
                           late=s['late'],stop=s['stops'],beyond=sum(pool[k]['beyond'] for k in ids),
                           lr=s['lr'],sha=status['hashes'][e]))
    out=dict(group=root.name,seed=cfg['seed'],init=status['init'],pool=len(pool),
             uncovered=counted.count(0),min_usage=min(counted),max_usage=max(counted),
             total_updates=cumulative,exposure=EPOCHS*PER_EPOCH,epochs=EPOCHS,
             mean_late=sum(e['late'] for e in epochs)/EPOCHS,
             mean_beyond=sum(e['beyond'] for e in epochs)/EPOCHS,
             peak_action_mib=max(read(root/'action'/f'epoch_{e:03d}.json')['peak_mib']
                                 for e in range(1,EPOCHS+1)))
    write(root/'audit_action.json',out)
    write_csv(root/'audit_action.csv',epochs)
    stamp('ACTION_OK',out)
    return out


def verify_validation(rows,ref,cap=CAP):
    assert len(rows)==len(ref)==80
    for row,b in zip(rows,ref):
        for key in ('name','base_sha','base_sse','base_bg','base_bytes','target'):
            assert row[key]==b[key]
        assert row['cap']==cap
        path=row['action_list']
        assert len(path)==len({k for k,d in path})==row['attempted']<=cap
        assert all(abs(d)==1 and 0<=k<81920 for k,d in path)
        fail=row['trial_bytes']>row['base_bytes']
        assert fail==(row['reason']=='bytes') and (not path)==(row['reason']=='stop')
        assert row['edits']==(0 if fail else len(path))
        for k,other in [('sse','sse'),('bg','bg'),('size','bytes'),('sha','sha')]:
            assert row[k]==row[('base_' if fail else 'trial_')+other]
        assert row['size']<=row['base_bytes']
    return gain(values(rows,'base_sse'),values(rows,'sse'))


def valid(root,with_endpoints=False):
    base=read(root.parent/'val_P.json')['rows']
    criterion=read(root/'criterion.json')
    assert criterion['val']==[r['name'] for r in base]
    assert criterion['fit']==read(root/'action/config.json')['names']
    assert len(criterion['fit'])==563 and not set(criterion['fit']).intersection(criterion['val'])
    lock=read(root/'selection.json')
    assert lock['criterion']==digest(root/'criterion.json')
    assert lock['action_done']==digest(root/'action.done.json')
    baseline=read(root/'action/config.json')['init_trainable_sha']
    table=[]
    for e in range(1,EPOCHS+1):
        name=f'epoch_{e:03d}'
        proof=read(root/'epochs'/f'{name}.json')
        f=policy_path(root,e)
        af=root/'action'/f'{name}.pt'
        heads=root/'heads'/f'{name}.pt'
        assert proof['policy_sha']==digest(f)
        assert proof['action_sha']==digest(af)
        assert proof['head_sha']==digest(heads)
        if with_endpoints:
            endpoints=root/'endpoints'/f'{name}.pt'
            assert proof['endpoints_sha']==digest(endpoints)
            raw=load(endpoints)
            assert raw['names']==criterion['fit'] and (raw['target']<=raw['length']).all()
        saved=load(f)
        assert saved['arch']==POLICY and saved['epoch']==e and saved['stop_epoch']==60
        policy=from_checkpoint(f)
        assert_state(policy.base.state_dict(),load(af)['weights'])
        hist=load(heads)
        assert len(hist['heads'])==61 and len(hist['loss'])==60 and hist['seed']==1729
        torch.manual_seed(hist['seed'])
        init=build(POLICY).head
        assert_state(dict(init.named_parameters()),
                     {k:hist['heads'][0][k] for k,v in init.named_parameters()})
        assert_state(policy.head.state_dict(),hist['heads'][60])
        r=proof['rows']
        g=verify_validation(r,base)
        s=proof['stats']
        assert abs(g-s['gain'])<1e-9 and s==lock['stats'][e-1]
        train=read(af.with_suffix('.json'))
        subset=lambda records:gain(values(records,'base_sse'),values(records,'sse'))
        table.append(dict(group=root.name,epoch=e,val_db=g,old16_db=subset(r[:16]),
                          added64_db=subset(r[16:]),unprotected_db=s['trial_gain'],
                          bytes=s['delta_bytes'],fallback=s['fallback'],better=s['improved'],
                          worse=s['worse'],edits=s['mean_edits'],attempted=s['mean_attempted'],
                          train_nll=train['train_nll'],stop_loss=proof['head_loss'],
                          train_stop_target=proof['stop_target_mean'],sha=proof['policy_sha']))
    seq=[r['val_db'] for r in table]
    best=seq.index(max(seq))+1
    avgs=[sum(seq[k:k+5]) for k in range(EPOCHS-4)]
    stable=avgs.index(max(avgs))+3
    assert (lock['best'],lock['last'],lock['stable'])==(best,EPOCHS,stable)
    for k in ('best','stable','last'):
        e=lock[k]
        assert digest(policy_path(root,e))==lock[k+'_sha']
        tag=f'{root.name}E{e:02d}'
        recheck=read(root/'verify'/f'{tag}.json')
        assert recheck['roundtrip'] and recheck['rows']==read(root/'epochs'/f'epoch_{e:03d}.json')['rows']
        for row in recheck['rows']:
            f=root/'verify'/tag/(Path(row['name']).stem+'.flx')
            assert f.read_bytes()[:4]==b'FLX1' and digest(f)==row['sha'] and f.stat().st_size==row['size']
    write_csv(root/'audit_validation.csv',table)
    stamp('VALIDATION_OK',root.name,best,stable,EPOCHS,[seq[e-1] for e in (best,stable,EPOCHS)])
    return table


def tested(root,prior,rl=False):
    complete=read(root/'test.done.json')
    check=read(root/'evaluation_lock.json')
    assert complete['decision']==check['decision']==digest(root/'selection.json')
    for k,f in [('config','config.json'),('packet_rows','rows.json'),('metrics','summary.json')]:
        assert complete[k]==digest(root/'test'/f)
    lock=read(root/'selection.json')
    if not rl:
        assert check['weights']=={k.title():lock[k+'_sha'] for k in ('best','last','stable')}
    past=read(prior)
    old={tag:[r for r in past if r['method']==tag] for tag in ('L','P_8','P_32')}
    assert len(old['L'])==664
    baseline={r['name']:r for r in old['L']}
    group=verify_folder(root/'test',check['weights'],baseline,'test')
    stats=metrics('test',group,old)
    compare_recorded(stats,read(root/'test/summary.json'))
    for r in stats:
        r['group']=root.name
        if not rl:
            r['epoch']=lock[r['model'].lower()]
    write_csv(root/'audit_test.csv',stats)
    stamp('TEST_OK',root.name,[round(r['gain_db'],6) for r in stats])
    return group,stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--previous-test',type=Path,required=True)
    parser.add_argument('--endpoints',action='store_true')
    args=parser.parse_args()
    fix_precision()
    actions(args.root,args.labels,args.parent)
    valid(args.root,args.endpoints)
    tested(args.root,args.previous_test)
