"""Recompute group credit and all archived validation comparisons on CPU.

This reads one pre-existing arm per call. Counterfactual formulas below are
arithmetic diagnostics on exactly the same eight recorded suffixes. They are
not alternate training runs or additional policy evaluations.
"""
import csv,json,sys,random,hashlib
from collections import Counter
from report import ROOT,aligned,load,save_csv,read,vector,compare
from credit_check import norm
from check_legacy import hashfile
import numpy as np
ARMS={'A1':('return',0.),'A2':('step',.9),'A3':('return',.9),'A4':('return',1.)}
def scheduled(names,seed,n):
    rng=random.Random(seed);names=list(names);rng.shuffle(names)
    phase={q:j%4 for j,q in enumerate(names)}
    for i in range(n):
        rng.shuffle(names)
        yield [(q,(phase[q]+i)%4,rng.randrange(1,2**31)) for q in names]
def directory(k):
    if k=='A3':return ROOT/'assets/history/r4-block-grpo-1228/A3'
    return ROOT.parent/'r4-block-grpo'/k
def sha(xs):return hashlib.sha256(json.dumps(xs,sort_keys=True).encode()).hexdigest()
def check(x,arm):
    a=np.asarray(x['reached'],bool);q=np.asarray(x['quality']);depth=x['depth']
    assert 0<=depth<=x['requested']<4 and 1<=len(a)<=4-depth
    assert a.shape==(len(a),8) and q.shape==(depth+len(a),8)
    assert a[0].all() and not np.any(a[1:]&~a[:-1])
    initial=0 if depth==0 else q[depth-1,0]
    if depth:assert (q[:depth]==q[:depth,:1]).all()
    chosen=np.asarray(x['selected'])
    assert chosen.min()>=-1 and chosen.max()<len(q)
    before=np.where(chosen<0,0.,q[chosen,np.arange(8)])
    trials=np.asarray(x['bytes_trial']);keep=(trials>0)&(trials<=x['bytes_L'])
    assert np.all((trials==0)==(chosen<0))
    expected=np.where(chosen<0,'selection',np.where(keep,'accepted','bytes'))
    assert np.array_equal(expected,x['reason'])
    assert np.array_equal(np.where(keep,trials,x['bytes_L']),x['bytes_sent'])
    assert all(k or h==x['L_sha'] for k,h in zip(keep,x['sent_sha']))
    assert np.array_equal(before,x['pre_delivery'])
    final=np.where(keep,before,0.)
    assert np.array_equal(final,x['returned'])
    rewards=np.diff(np.vstack((np.full(8,initial),q[depth:])),axis=0)
    ends=a.sum(0)-1
    rewards[~a]=0.
    rewards[ends,np.arange(8)]+=final-q[depth+ends,np.arange(8)]
    rtg=(rewards*(.9**np.arange(len(a)))[:,None]).sum(0)
    raw=rtg if arm in ['A2','A3'] else rewards[0] if arm=='A1' else rewards.sum(0)
    adv=norm(raw,a[0]) if arm!='A2' else (norm(rewards,a)*(.9**np.arange(len(a)))[:,None]).sum(0)
    err=max(float(np.max(np.abs(t-u))) for t,u in [
        (rewards,x['rewards']),(adv,x['advantages']),(raw,x['rtg']),(rewards.sum(0),final-initial)])
    assert err<1e-6,(arm,err)
    # Test how much information a sampled group can carry about final delivery.
    tv=final.max()-final.min()
    v0=rewards[0].max()-rewards[0].min()
    active=abs(adv)>1e-6
    fin=final-final.mean()
    eligible=active & (abs(fin)>1e-6)
    return dict(error=err,requested=x['requested'],depth=depth,trials=x['trials'],
      sent=int(keep.sum()),bytes=int((trials>x['bytes_L']).sum()),no_trial=int((trials==0).sum()),
      num_actual=x['real_states'],mined=int(np.sum(np.array(x['steps'])[0,:,2])),
      no_gradient=int(not active.any()),no_delivery_variation=int(tv<1e-6),no_first_variation=int(v0<1e-6),
      censored_first=int(v0<1e-6 and tv>=1e-6),adv_without_variation=int(tv<1e-6 and active.any()),
      unique=len(set(x['sent_sha'])),same_file=int(len(set(x['sent_sha']))==1),early=int(depth<x['requested']),
      signs=int(eligible.sum()),opposite=int((adv[eligible]*fin[eligible]<0).sum()),
      spread=tv,first_spread=v0,pre=float(before.mean()),terminal=float(final.mean()),
      key=sha([x[k] for k in ('name','seed','steps','depth','quality','selected','sent_sha')]))
def audit(arm):
    old=directory(arm);cfg=read(old/'config.json');history=read(old/'history.json')
    assert ARMS[arm]==(cfg['method'],cfg['gamma'])
    assert cfg['arm']==arm and cfg['passes']==2 and cfg['seed']==122809
    assert cfg['group']==cfg['batch']==cfg['block']==8
    assert not cfg['one'] and not cfg['supervised']
    assert len(history)==(9 if arm=='A3' else 11)
    epochs=[];schedules=list(scheduled(cfg['planned'],cfg['seed'],len(history)-1))
    base,anchor=load('E00','hold')
    assert set(cfg['planned'])==set(read(ROOT/'assets/training_ids.json')['fit'])
    out=ROOT/'block_archive'/arm
    out.mkdir(parents=True,exist_ok=True)
    allrows=[]
    for i,r in enumerate(history):
        assert r['epoch']==i and hashfile(old/r['checkpoint'])==r['digest']
        hold=read(old/f'hold-{i:02d}.json')
        aligned(base,hold)
        assert all(p['size']<=p['L_size']==b['size'] and p['L_sha']==b['sha'] for b,p in zip(base,hold))
        d=compare(anchor,hold)
        actual=10*np.log10(vector(base).sum()/vector(hold).sum())
        assert abs(actual-r['validation']['gain'])<1e-7
        if not i:
            aligned(anchor,hold,True)
            continue
        file=old/f'groups-{i:02d}.jsonl'
        rows=[json.loads(z) for z in file.read_text().splitlines()]
        assert [(q['name'],q['requested'],q['seed']) for q in rows]==schedules[i-1]
        assert len(set(q['name'] for q in rows))==len(rows)==r['groups']==583
        f=[check(x,arm) for x in rows]
        allrows.extend(dict(arm=arm,epoch=i,name=orig['name'],**v) for orig,v in zip(rows,f))
        def total(k):return sum(z[k] for z in f)
        assert total('trials')==r['trial_files'] and total('num_actual')==r['real_states']
        assert len(read(old/f'updates-{i:02d}.json'))==r['updates']
        fields=['sent','bytes','no_trial','num_actual','mined','trials','no_gradient','no_delivery_variation',
                'no_first_variation','censored_first','adv_without_variation','same_file','early','signs','opposite']
        epochs.append(dict(arm=arm,epoch=i,groups=len(rows),suffixes=8*len(rows),gain=actual,**d,
          updates=r['updates']*cfg['passes'],time=r['epoch_seconds'],train_s=r['train_seconds'],kl=r['training']['kl_to_frozen'],
          error=max(z['error'] for z in f),schedule=sha(schedules[i-1]),file_sha=hashfile(file),prefix=sha([z['key'] for z in f[:8]]),
          **{k:total(k) for k in fields}))
    save_csv(out/'epochs.csv',epochs);save_csv(out/'groups.csv',allrows)
    print(arm,'epochs',len(epochs),'best/last',round(max(z['gain'] for z in epochs),4),
          round(epochs[-1]['gain'],4),'error',max(z['error'] for z in epochs),'total',len(allrows))
    print({k:sum(z[k] for z in epochs) for k in ('same_file','no_gradient','no_delivery_variation','censored_first',
          'adv_without_variation','opposite','signs','early','updates','num_actual','trials')})
if __name__=='__main__':audit(sys.argv[1])

