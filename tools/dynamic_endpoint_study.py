"""Development-only calibration of packet acceptance with one linear head.

Never scores on the main or transfer evaluation sets. The fitter accepts only
estimated signals and observed gate bits. Target scores first enter in report().
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from dynamic_controls import read, group
from dynamic_adoption import split
from verify_overnight import ROOT, RESULTS, boot_delta, check_sources, load, sha, write_table

sys.path.insert(0,str(ROOT/'experiments/code-editing/src'))
from dynamic_prefix import FEATURES, choose, probabilities


RULES=('last','peak','bitmap','bits','calibrated','all_trials')
DATA=RESULTS/'dynamic-1227'


def success(points):
    return [int(p['within'] and p['guard']) for p in points]


def design(records):
    """Strip every measurement except the binary target before fitting."""
    return [(np.asarray(r['inputs']['x'],float).reshape(-1,len(FEATURES)),
             np.array(success(r['points']),float)) for r in records]


def fit(samples,width):
    assert width in (2,len(FEATURES))
    x=np.concatenate([r[0] for r in samples])[:,:width]
    labels=np.concatenate([r[1] for r in samples])
    w=np.concatenate([np.full(len(y),1./len(y)) for _,y in samples if len(y)])
    assert len(w)==len(labels)==len(x) and np.all((labels==1)|(labels==0))
    assert labels.min()<labels.max() and np.isfinite(x).all()
    mean=np.average(x,axis=0,weights=w)
    scale=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(.02)
    h=np.column_stack((np.ones(len(x)),((x-mean)/scale).clip(-6,6)))
    beta=np.zeros(1+width)
    regularize=np.r_[0.,np.ones(width)]
    def objective(b):
        v=h@b
        return w@(np.logaddexp(0.,v)-v*labels)+.5*np.sum(regularize*b*b)
    for _ in range(50):
        p=expit(h@beta)
        grad=h.T@(w*(p-labels))+regularize*beta
        if np.linalg.norm(grad,ord=np.inf)<1.e-8:
            break
        hess=h.T@((w*p*(1-p))[:,None]*h)+np.diag(regularize)
        step=np.linalg.solve(hess,grad)
        rate=1.
        while objective(beta-rate*step)>objective(beta)-.0001*rate*(grad@step)+1.e-12:
            rate*=.5
            assert rate>=1.e-8
        beta=beta-rate*step
    else:
        raise RuntimeError('Logistic regression did not converge')
    return dict(columns=list(FEATURES[:width]),mean=mean.round(8).tolist(),scale=scale.round(8).tolist(),
                weight=beta[1:].round(8).tolist(),bias=round(float(beta[0]),8))


def models(samples):
    return {'bits':fit(samples,2),'calibrated':fit(samples,len(FEATURES))}


def selected(record,method,model=None):
    """Only all_trials uses the measured outcomes to choose an index."""
    if method=='all_trials':
        available=[(p['delta_w'],p['step']) for p in record['points'] if p['guard'] and p['within']]
        i=min(available+[(0.,0)])[1]
    else:
        i=choose(record['inputs'],method,model)
    out=record['base']
    reason='stop'
    if i:
        trial=record['points'][i-1]
        reason='quality' if not trial['guard'] else 'bytes' if not trial['within'] else 'accepted'
        if reason=='accepted':
            out=trial
    return dict(name=record['name'],method=method,attempted=i,reason=reason,step=out.get('step',0),
                **{k:out[k] for k in ('sha','luma_sha','size','sse','bg')})


def validate(folder,phase,root):
    meta=load(folder/'info.json')
    check_sources(meta['source'])
    split=load(RESULTS/'seq32/split.json')
    names=split['train']+split['val']
    assert meta['phase']==phase and meta['features']==list(FEATURES)
    assert len(names)==len(set(names))==663
    assert meta['names']==dict(data=names,verify=names[583:],smoke=names[:2]+names[-2:])[phase]
    assert meta['config']==sha((root/'frozen.json').read_bytes())
    assert meta['frozen']==sha((root/'sources.json').read_bytes())
    return meta


def observations(folder,root,smoke=False):
    meta=validate(folder,'smoke' if smoke else 'data',root)
    prior=group(read(root/'budgets/details.csv'))
    control={r['name']:r for r in prior['S24']}
    initial={r['name']:r for r in prior['L']}
    assert len(initial)==len(control)==80
    if not smoke:
        assert set(meta['names'][583:])==set(control)
    data=[]
    for name in meta['names']:
        item=load(folder/(Path(name).stem+'.json'))
        x=item['inputs']
        base=item['base']
        assert item['name']==name and base['size']>0 and base['sse']>0 and base['bg']>0 and base['target']>0
        assert set(x)=={'x','gain','valid'}
        assert len(item['points'])==len(x['valid'])==len(x['gain'])==len(x['x'])<=24
        for i,p in enumerate(item['points'],1):
            assert i==p['step'] and p['gap']<2.e-4 and 0<p['size']
            assert p['within']==(p['size']<=base['size'])
            assert p['sse']>0 and p['bg']>0
            assert len(p['sha'])==len(p['luma_sha'])==64
            if p['guard']:
                assert p['delta_w']<0 and p['bg']+p['sse']<=1.0101*(base['bg']+base['sse'])
            features=x['x'][i-1]
            assert len(features)==len(FEATURES) and np.isfinite(features).all() and features[5]==i
            assert features[3]%8==0 and features[0]==features[2]+features[4]
        choice=selected(item,'last')
        assert choice['attempted']==item['original']
        if name in control:
            old=control[name]
            assert initial[name]['sha']==base['sha'] and initial[name]['luma_sha']==base['luma_sha']
            for k in ('sha','luma_sha','sse','bg','size','attempted','reason'):
                assert str(choice[k])==old[k],(name,k)
            assert choice['step']==int(old['edits'])
        data.append(item)
    return meta,data


def constant_probability(samples):
    '''Each image has equal mass, regardless of how many prefixes were measured.'''
    rate=np.array([labels.mean() for _,labels in samples if len(labels)])
    assert len(rate) and np.isfinite(rate).all() and np.all((0<=rate)&(rate<=1))
    return float(rate.mean())


def calibration(scope,records,names):
    '''Accuracy of the gate prediction, evaluated before any selection.'''
    groups=group([r for r in records if r['name'] in names])
    assert set(groups)=={'constant','bits','calibrated'}
    base=groups['constant']
    n=len(base)
    assert 0<n==len({v['name'] for v in base})<=len(names)
    actual=[(v['name'],v['n'],v['actual']) for v in base]
    assert all(v['n']>0 for v in base)
    losses={k:np.array([v['brier'] for v in rows]) for k,rows in groups.items()}
    draw=np.random.default_rng(20261227).integers(n,size=(5000,n))
    for key,rows in groups.items():
        assert [(v['name'],v['n'],v['actual']) for v in rows]==actual
        values=losses[key]
        assert np.all((0<=values)&(values<=1))
        entry=dict(scope=scope,method=key,images=n,empty=len(names)-n,
                   prefixes=sum(r['n'] for r in rows),actual=np.mean([r['actual'] for r in rows]),
                   predicted=np.mean([r['predicted'] for r in rows]),brier=values.mean())
        for ref in ('constant','bits'):
            delta=values-losses[ref]
            lo,hi=np.percentile(delta[draw].mean(1),[2.5,97.5])
            entry.update({'vs_'+ref:delta.mean(),ref+'_lo':lo,ref+'_hi':hi})
        yield entry


def report(scope,items,rows,out):
    n=len(items)
    assert len(rows)==len(RULES)*n
    before=np.array([r['base']['sse'] for r in items])
    bg=np.array([r['base']['bg'] for r in items])
    original=np.array([r['base']['size'] for r in items])
    sample=np.random.default_rng(20261227).integers(n,size=(5000,n))
    groups=group(rows)
    ref=groups['last']
    actual=np.array([r['sse'] for r in ref])
    for rule in RULES:
        r=groups[rule]
        assert [q['name'] for q in items]==[v['name'] for v in r]
        size=np.array([v['size'] for v in r])
        error=np.array([v['sse'] for v in r])
        after_bg=np.array([v['bg'] for v in r])
        assert (size<=original).all()
        gain,lo,hi=boot_delta(before,error,sample)
        diff,dl,dh=boot_delta(actual,error,sample)
        reasons=[v['reason'] for v in r]
        out.append(dict(scope=scope,method=rule,images=n,gain=gain,lo=lo,hi=hi,
                        vs_last=diff,diff_lo=dl,diff_hi=dh,bg=10*np.log10(bg.sum()/after_bg.sum()),
                        bytes=int(size.sum()),delta_bytes=int((size-original).sum()),
                        accepted=reasons.count('accepted'),quality=reasons.count('quality'),
                        oversized=reasons.count('bytes'),stop=reasons.count('stop'),
                        changed=sum(v['sha']!=u['sha'] for u,v in zip(ref,r,strict=True)),
                        better=int((error<actual).sum()),same=int((error==actual).sum()),
                        worse=int((error>actual).sum()),over=int((size>original).sum())))


def verification_rows(rows,names):
    wanted=set(names)
    assert len(wanted)==len(names)
    subset=[r for r in rows if r['method']=='calibrated' and r['name'] in wanted]
    assert len(subset)==len(wanted) and {v['name'] for v in subset}==wanted
    return {v['name']:v for v in subset}


def verify(folder,root,model_path,records,rows):
    meta=validate(folder,'verify',root)
    assert meta['weights']==sha(model_path.read_bytes())
    expected=verification_rows(rows,meta['names'])
    output=[]
    assert len(expected)==len(records)==80
    for name,item in zip(meta['names'],records,strict=True):
        path=folder/(Path(name).stem+'.json')
        rec=load(path)
        packet=path.with_suffix('.flx').read_bytes()
        assert rec['name']==name==item['name']
        assert rec['sha']==sha(packet) and rec['size']==len(packet)<=item['base']['size']
        assert rec['baseline']==item['base']['sha']
        predict=expected[name]
        assert all(predict[k]==rec[k] for k in ('sha','luma_sha','reason','size'))
        assert rec['step']==predict['attempted']
        assert rec['checks']==int(rec['reason']!='stop')
        assert rec['trials']==int(rec['reason'] in ('accepted','bytes'))
        output.append(rec)
    return output


def audit(folder,root,out,verification=None,smoke=False):
    meta,data=observations(folder,root,smoke)
    count=sum(len(r['points']) for r in data)
    print('Rechecked',len(data),'training-split paths,',count,'encoded and decoded prefixes')
    if smoke:
        return
    out.mkdir(exist_ok=True,parents=True)
    train=design(data[:583])
    fixed=models(train)
    fitted=dict(training=meta['names'][:583],config=meta['config'],**fixed)
    model_path=out/'model.json'
    model_path.write_text(json.dumps(fitted,indent=1,allow_nan=False)+'\n')
    subsets=[[r for j,r in enumerate(train) if j%5!=i] for i in range(5)]
    fold=[models(samples) for samples in subsets]
    constants=[constant_probability(samples) for samples in [*subsets,train]]
    rows=[]
    validation=[]
    for i,item in enumerate(data):
        heads=fold[i%5] if i<583 else fixed
        for rule in RULES:
            rows.append(selected(item,rule,heads.get(rule)))
        x=np.array(item['inputs']['x'])
        if len(x):
            y=np.array(success(item['points']))
            constant=constants[i%5 if i<583 else -1]
            estimates={'constant':np.full(len(x),constant)}
            estimates.update({key:probabilities(x,head) for key,head in heads.items()})
            for key,p in estimates.items():
                validation.append(dict(name=item['name'],method=key,n=len(y),
                                    actual=y.mean(),predicted=p.mean(),brier=np.mean((p-y)**2)))
    summary,accuracy,decomposition=[],[],[]
    for scope,span in [('dev80',slice(583,None)),('hold64',slice(583,647)),
                       ('val16',slice(647,None)),('crossfit583',slice(0,583))]:
        subset=data[span]
        names={r['name'] for r in subset}
        selected_rows=[r for r in rows if r['name'] in names]
        report(scope,subset,selected_rows,summary)
        accuracy.extend(calibration(scope,validation,names))
        groups=group(selected_rows)
        reference=groups['last']
        draws=np.random.default_rng(20261227).integers(len(reference),size=(5000,len(reference)))
        pieces=split(reference,groups['calibrated'],draws)
        rec,=[v for v in summary if v['scope']==scope and v['method']=='calibrated']
        np.testing.assert_allclose(sum(r['contribution_pct'] for r in pieces),
                                   100*(1-10**(-rec['vs_last']/10)),atol=1.e-11)
        assert sum(r['images'] for r in pieces)==len(subset)
        decomposition.extend(dict(scope=scope,**v) for v in pieces)
    write_table(out/'brier.csv',accuracy)
    write_table(out/'adoption.csv',decomposition)
    write_table(out/'files.csv',rows)
    write_table(out/'summary.csv',summary)
    write_table(out/'probability.csv',validation)
    if verification:
        verified=verify(verification,root,model_path,data[583:],rows)
        write_table(out/'verified.csv',verified)
        print('Matched all',len(verified),'development files in the one-trial encoder')
    for r in summary:
        if r['scope']=='dev80' or r['method']=='calibrated':
            print(r['scope'],r['method'],round(r['gain'],3),'delta',round(r['vs_last'],3),
                  'CI',round(r['diff_lo'],3),round(r['diff_hi'],3),
                  'fallbacks',r['images']-r['accepted'])
    print('Fitted model',sha(model_path.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--verify',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--root',type=Path,default=DATA)
    p.add_argument('--out',type=Path,default=DATA/'endpoint')
    a=p.parse_args()
    audit(a.data,a.root,a.out,a.verify,a.smoke)
