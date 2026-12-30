"""CPU/NumPy replay of the complete group-level GRPO ledger, including selection.

This audit does not require the private FTIC model, predictions or masks. File
integrity is checked separately on the server with access to the actual packets.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def write(path,rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def close(x,y,tol=1e-8):
    if not np.allclose(x,y,rtol=tol,atol=tol):
        raise AssertionError((x,y))


def schedule(meta):
    rng=random.Random(meta['seed'])
    order=list(meta['planned'])
    rng.shuffle(order)
    phase=dict(zip(order,range(len(order))))
    epochs=[]
    for i in range(meta['epochs']):
        rng.shuffle(order)
        epochs.append([(s,(phase[s]+i)%(32//meta['block']),rng.randrange(1,2**31)) for s in order])
    encoded=json.dumps(epochs).encode()
    assert hashlib.sha256(encoded).hexdigest()==meta['schedule_digest']
    return epochs


def z(x):
    return (x-x.mean())/max(1.e-6,x.std())


def replay(row,meta):
    """Recreate the corrected return from chosen checkpoints and the byte gate."""
    n=meta['group']
    assert len(row['sent_sha'])==len(row['reason'])==n
    ids=np.arange(n)
    depth=row['depth']
    mask=np.asarray(row['reached'],dtype=bool)
    quality=np.asarray(row['quality'],float)
    length=mask.sum(axis=0)
    assert mask.shape==(len(quality)-depth,n) and mask[0].all()
    assert (mask[1:]<=mask[:-1]).all()
    assert 0<=depth<=row['requested']<32//meta['block']
    assert len(quality)<=32//meta['block']
    assert (quality[:depth]==quality[:depth,:1]).all()
    steps=np.asarray(row['steps'],int)
    assert steps.shape==(*mask.shape,3) and np.all(steps[~mask]==0)
    assert np.all((steps[...,0]>=steps[...,1]) & (steps[...,2]>=steps[...,0]))
    assert np.all((steps>=0)&(steps<=meta['block']))
    assert np.all(steps[...,1][:-1].astype(bool)==mask[1:])
    assert np.all(steps[...,0].sum(0)==row['planned'])
    assert row['real_states']==depth+np.count_nonzero(steps[...,1])
    chosen=np.asarray(row['selected'],int)
    assert ((chosen>=-1)&(chosen<depth+length)).all()
    before=np.where(chosen>=0,quality[chosen,ids],0.)
    close(before,row['pre_delivery'])
    attempted=np.asarray(row['bytes_trial'])
    accepted=(chosen>=0)&(attempted<=row['bytes_L'])
    assert (attempted[chosen<0]==0).all() and (attempted[chosen>=0]>0).all()
    assert (np.where(accepted,attempted,row['bytes_L'])==row['bytes_sent']).all()
    assert (np.where(accepted,'accepted',np.where(chosen<0,'selection','bytes'))==row['reason']).all()
    assert (accepted==(np.asarray(row['sent_sha'])!=row['L_sha'])).all()
    assert row['trials']==sum(attempted>0)
    assert all(0<t<=row['bytes_L'] for t in row['bytes_sent'])
    assert all(len(t)==64 for t in [*row['sent_sha'],row['L_sha']])
    final=np.where(accepted,before,0.)
    close(final,row['returned'])
    parent=quality[depth-1] if depth else np.zeros(n)
    reference=np.vstack((parent,quality[depth:]))
    increments=np.diff(reference,axis=0)
    increments[~mask]=0.
    increments[length-1,ids]=final-reference[length-1,ids]
    close(increments,row['rewards'])
    close(increments.sum(0),final-parent)
    assert row['reconciliation']<1.e-9
    factors=meta['gamma']**np.arange(len(mask))
    rtg=factors@increments
    close(rtg,row['rtg'])
    if meta['arm']=='A2':
        normalized=np.zeros_like(increments)
        for k,m in enumerate(mask):
            normalized[k,m]=z(increments[k,m])
        adv=factors@normalized
    else:
        adv=z(rtg)
    close(adv,row['advantages'],2e-8)
    if meta['arm']=='A4':
        close(adv,z(final),2e-8)
    return dict(depth=depth,proposals=row['trials'],distinct=row['trials_distinct'],
          accepted=int(accepted.sum()),overflow=row['reason'].count('bytes'),
          different=len(set(row['sent_sha'])),real=row['real_states'],
          zero=int(np.max(np.abs(adv))<=1.e-6),tokens=int(steps[0,:,2].sum()),
          suffix_decisions=int(steps[...,2].sum()),suffix_actions=int(steps[...,0].sum()),
          trained_actions=int(steps[0,:,0].sum()),
          reward=float(final.mean()),spread=float(final.std()),adv_std=float(adv.std()))


def hold(folder,meta,r):
    e=r['epoch']
    rows=load(folder/f'hold-{e:02d}.json')
    assert [x['name'] for x in rows]==meta['hold']
    assert all(x['size']<=x['L_size'] and x['calls']==int(meta['one']) for x in rows)
    assert all(0<=x['edits']<=x['planned']<=32 for x in rows)
    assert all((x['sha']==x['L_sha'])==(x['edits']==0) for x in rows)
    assert all(x['method']==meta['run'] for x in rows)
    metrics=r['validation']
    total=lambda k:sum(x[k] for x in rows)
    gain=10*math.log10(total('L_sse')/total('sse'))
    close(metrics['gain'],gain)
    close(metrics['target'],10*math.log10(255**2*total('target')/total('sse')))
    assert metrics['bytes']==total('size') and metrics['calls']==total('calls')
    assert metrics['bytes_fallback']==sum(x['reason']=='bytes' for x in rows)
    assert metrics['worse']==sum(x['sse']>x['L_sse'] for x in rows)
    for x in rows:
        assert x['target']==sum(o['area'] for o in x['objects'])
        close(x['sse'],sum(o['sse'] for o in x['objects']))
    assert digest(folder/r['checkpoint'])==r['digest']
    if meta['supervised']:
        assert digest(folder/r['delta'])==r['delta_sha256']
    return rows


def audit(folder,out,*,partial=False,code=None):
    out.mkdir(parents=True,exist_ok=True)
    meta=load(folder/'config.json')
    run=meta['run']
    assert meta['arm'] in ('A1','A2','A3','A4')
    assert meta['gamma']==dict(A1=0.,A2=.9,A3=.9,A4=1.)[meta['arm']]
    assert meta['method']==('step' if meta['arm']=='A2' else 'return')
    assert meta['block']==8 and meta['group']==8 and meta['passes']==2
    assert meta['lr']==.00001 and meta['clip']==.2
    assert meta['reward_weights']==[.7,.3] and meta['sse_epsilon']==1.
    assert meta['job']['observation']==('initial' if meta['one'] else 'zero')
    assert meta['job'].get('stable_ties',False)==(not meta['one'])
    all_names=meta['planned']+meta['hold']+meta['val']
    assert len(set(all_names))==len(all_names)
    if run!='pilot':
        assert len(meta['planned'])==583 and len(meta['hold'])==64 and len(meta['val'])==16
        assert meta['epochs']==10
    if code is None:
        code=Path(__file__).resolve().parents[1]
    for name,h in meta['sources'].items():
        file=code/('ops' if name.startswith('train_') else 'src')/name
        assert digest(file)==h,(name,h)
    schedule_all=schedule(meta)
    history=load(folder/'history.json')
    assert len(history)==meta['epochs']+1 or partial
    assert [r['epoch'] for r in history]==list(range(len(history)))
    best=max(history,key=lambda r:r['validation']['gain'])
    assert best==load(folder/'best.json')
    totals=[]
    details=[]
    anchors=None
    for rec in history:
        ep=rec['epoch']
        rows=hold(folder,meta,rec)
        key=[(r['L_sha'],r['L_sse'],r['L_size']) for r in rows]
        if anchors is None:
            anchors=key
        assert anchors==key
        val=rec['validation']
        items=[]
        if ep:
            pending=[]
            by_batch=[]
            expected=[v for v in schedule_all[ep-1] if v[0] not in rec['skipped']]
            with (folder/f'groups-{ep:02d}.jsonl').open() as f:
                for v,line in zip(expected,f,strict=True):
                    row=json.loads(line)
                    assert (row['name'],row['requested'],row['seed'])==v
                    data=replay(row,meta)
                    items.append(data)
                    pending.append(data['tokens'])
                    if len(pending)==meta['batch']:
                        by_batch.append(sum(pending))
                        pending=[]
            if pending:
                by_batch.append(sum(pending))
            updates=load(folder/f'updates-{ep:02d}.json')
            assert len(updates)==rec['updates']
            assert [u['tokens'] for u in updates]==by_batch
            assert all(all(math.isfinite(v) for v in u.values()) and u['old_logp_error']<1e-3 for u in updates)
            assert rec['real_states']==sum(r['real'] for r in items)
            assert rec['trial_files']==sum(r['proposals'] for r in items)
            assert rec['failures']==sum(r['overflow'] for r in items)
            assert rec['zero_advantage_groups']==sum(r['zero'] for r in items)
            assert rec['depths']==dict(Counter(str(r['depth']) for r in items))
            close(rec['group_return'],np.mean([r['reward'] for r in items]))
            for k,v in rec['training'].items():
                close(v,np.mean([u[k] for u in updates]))
            if meta['supervised']:
                aux=load(folder/f'auxiliary-{ep:02d}.json')
                assert aux['epoch']==ep and aux['crops']==sum(t['real']-t['depth'] for t in items)
            for d in range(4):
                part=[r for r in items if r['depth']==d]
                if not part:
                    continue
                details.append(dict(run=run,epoch=ep,depth=d,groups=len(part),
                           **{k:np.mean([r[k] for r in part]) for k in part[0] if k!='depth'}))
        assert rec['groups']==len(items)
        stats=rec.get('training',{})
        totals.append(dict(run=run,arm=meta['arm'],epoch=ep,hold_gain=val['gain'],
              hold_small=val['small_gain'],hold_worse=val['worse'],edits=val['edits'],
              hold_fallback=val['bytes_fallback'],groups=len(items),
              suffixes=len(items)*meta['group'],real_states=rec.get('real_states',0),
              rollout_decisions=sum(r['suffix_decisions'] for r in items),
              rollout_actions=sum(r['suffix_actions'] for r in items),
              trained_decisions=sum(r['tokens'] for r in items),
              trained_actions=sum(r['trained_actions'] for r in items),
              optimizer_steps=rec['updates']*meta['passes'],
              trials=rec.get('trial_files',0),distinct_trials=sum(r['distinct'] for r in items),
              byte_fallbacks=rec.get('failures',0),constant_groups=rec.get('zero_advantage_groups',0),
              kl_to_frozen=stats.get('kl_to_frozen',0.),clip=stats.get('clip_fraction',0.),
              seconds=rec['epoch_seconds']))
    write(out/'epochs.csv',totals)
    write(out/'depths.csv',details)
    best_trained=max(history[1:],key=lambda r:r['validation']['gain']) if len(history)>1 else None
    summary=dict(run=run,epoch=len(history)-1,complete=len(history)==meta['epochs']+1,
                 epoch0_dB=totals[0]['hold_gain'],best=best['epoch'],best_dB=best['validation']['gain'],
                 best_trained=best_trained['epoch'] if best_trained else None,
                 best_trained_dB=best_trained['validation']['gain'] if best_trained else None,
                 **{k:sum(t[k] for t in totals) for k in ('groups','suffixes','real_states','trials',
                                      'distinct_trials','byte_fallbacks','constant_groups','rollout_decisions',
                                      'rollout_actions','trained_decisions','trained_actions','optimizer_steps')})
    if summary['suffixes']:
        for field in ('rollout_decisions','rollout_actions','trained_decisions','trained_actions'):
            summary['mean_'+field]=summary[field]/summary['suffixes']
        assert summary['trained_actions']<=summary['trained_decisions']<=summary['suffixes']*meta['block']
        assert summary['trained_decisions']<=summary['rollout_decisions']<=summary['suffixes']*32
        assert summary['trained_actions']<=summary['rollout_actions']<=summary['rollout_decisions']
    (out/'verified.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,allow_nan=False))
    return summary


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    audit(a.folder,a.out,partial=a.partial)
