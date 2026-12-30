"""Independent CPU check of train-only teacher targets, gradients, models and readouts."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F
from response_policy import ResponseActor

EPS=1.e-4


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def read(p):
    return json.loads(p.read_text())


def csv_rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def signature(d):
    return hashlib.sha256(b''.join(k.encode()+v.detach().numpy().tobytes() for k,v in d.items())).hexdigest()


def close(a,b,tol=1.e-7):
    np.testing.assert_allclose(a,b,rtol=0.,atol=tol)


def forward(net,x):
    def layer(k,t):
        return F.linear(t,net[k+'.weight'],net[k+'.bias'])
    h=F.silu(layer('body.0',x))
    h=F.silu(layer('body.2',h))
    stop=layer('stop.2',F.silu(layer('stop.0',torch.cat([h.mean(0),h.amax(0)]))))
    return torch.cat((stop,layer('move',h).squeeze(1)))


def labels(root):
    path=root/'z-split'
    frozen=load(path/'check/inputs.pt')
    check=read(path/'check/manifest.json')
    assert frozen['x'].shape==(223,144,28)
    assert check['target']==signature({'targets':frozen['targets']})
    assert sha(path/'check/inputs.pt')==check['outputs']['inputs.pt']
    assert set(check['labels'])=={f'{i:02}.pt' for i in range(16)}
    k=0
    for j in range(16):
        file=f'{j:02}.pt'
        item=load(root/'z-pilot/result/raw'/file)
        table=load(root/'z-align/values'/file)
        assert item['fold']=='fit' and item['name']==table['name']
        last=0.
        for t,r in enumerate(item['rows']):
            assert r['step']==t and r['last']==last and 'truth' not in r
            a=r['choice']
            covered=a<0 or bool((r['keys']==r['zkeys'][a]).all(dim=1).any())
            assert covered==(t in table['rows'])
            if covered:
                assert (item['name'],t+1)==(frozen['names'][k],frozen['steps'][k])
                assert torch.equal(frozen['keys'][k],r['keys']) and r['valid'].all()
                truth=table['rows'][t].double().numpy()
                exact=last-truth[:,0]
                np.testing.assert_array_equal(exact.astype('f'),frozen['targets'][k].numpy())
                assert int(exact.argmax())==int(frozen['targets'][k].argmax())
                assert torch.equal(r['x'][:,1:9],frozen['x'][k,:,1:9])
                k+=1
            if a>=0:
                last=float(r['zval'][a,0])
    assert k==223 and len(set(frozen['names']))==16
    torch.manual_seed(122843)
    actor=ResponseActor()
    assert signature(actor.state_dict())==check['initial']
    schedule=torch.stack([torch.randperm(k) for _ in range(40)])
    assert hashlib.sha256(schedule.numpy().tobytes()).hexdigest()==check['batches']==read(root/'z-hard/fit/run.json')['batches_sha256']
    return frozen,actor,schedule


def trace_check(path,stage,data,model,order):
    d=path/stage
    joint=stage=='joint'
    log=read(d/'manifest.json')
    assert (log['updates'],len(log['history']))==(280,40)
    assert log['split_updates']==(591362 if joint else 0)
    raw=load(d/'trace.pt')
    norms=raw['norms'].numpy().astype(float)
    assert norms.shape==(280,2) and np.isfinite(norms).all() and (norms[:,0]>0).all()
    assert np.all(norms[:,1]>0) if joint else np.all(norms[:,1]==0)
    scores=raw['scores'].numpy().astype(float)
    neg=raw['mined'].numpy()-1
    assert scores.shape==(40,223,145) and np.isfinite(scores).all()
    assert neg.shape==(40,223) and (neg>=0).all()
    b=order[0,:32]
    start=load(d/'first.pt')
    assert torch.equal(start,raw['scores'][0,b])
    close(model(data['x'][b],torch.ones(32,144,dtype=torch.bool)).detach().numpy(),start.numpy(),.0005)
    values=data['targets'].numpy().astype(float)
    y=values.argmax(1)
    rows=np.arange(len(y))
    losses=[]
    for e,(s,selected,ref) in enumerate(zip(scores,neg,log['history'])):
        assert ref['epoch']==e+1 and ref['updates']==7*(e+1)
        margin=s[:,1:]-s[:,:1]-np.arcsinh(values)
        worst=np.where(values < -EPS,margin,-np.inf).max(axis=1)
        assert (values[rows,selected] < -EPS).all()
        close(margin[rows,selected],worst,5.e-6)
        raw_gap=np.stack([-margin[rows,y],worst],axis=-1)
        gaps=np.maximum(raw_gap,0)
        rank=np.where(gaps<1,.5*gaps*gaps,gaps-.5).mean()
        ce=(np.logaddexp.reduce(s,axis=1)-s[rows,y+1]).mean()
        close([ce,rank,ce+rank],[ref['ce'],ref['rank'],ref['total']],5.e-6)
        losses.append(max(abs(ce-ref['ce']),abs(rank-ref['rank'])))
    assert all(torch.isfinite(p).all() for p in load(d/'actor.pt').values())
    return dict(max_training_loss_error=float(max(losses)),online_negative_labels=int(neg.size),
        gradient_norms={name:dict(positive=int((v>0).sum()),minimum=float(v.min()),
                   maximum=float(v.max()),median=float(np.median(v)),clipped=int((v>limit).sum()))
                for name,v,limit in [('actor',norms[:,0],5.),('split',norms[:,1],1.)]})


def changes(root):
    path=root/'z-split'
    init=load(root/'reduced-followup/split/proxy.pt')
    end=load(path/'joint/split.pt')
    assert init['kind']==end['kind']=='split' and set(init['state'])==set(end['state'])
    parts=defaultdict(lambda:Counter())
    for name,v in end['state'].items():
        before=init['state'][name]
        assert torch.isfinite(v).all()
        key=name.split('.')[0]
        parts[key]['size']+=v.numel()
        parts[key]['changed']+=int((v!=before).sum())
        parts[key]['squared_change']+=float((v.double()-before.double()).square().sum())
        parts[key]['squared_base']+=float(before.double().square().sum())
    out={}
    for k,p in parts.items():
        assert (p['changed']==0)==(k=='anchor')
        distance=p['squared_change']**.5
        close(distance,read(path/'joint/manifest.json')['parameter_l2'][k],1.e-7)
        out[k]=dict(count=p['size'],changed=p['changed'],l2=distance,relative_l2=distance/(p['squared_base']**.5))
    assert sum(x['count'] for k,x in out.items() if k!='anchor')==591362
    return out


def audit_hold(root,folder,train_names):
    path=root/'z-split'
    states=csv_rows(folder/'states.csv')
    assert len(states)==128
    images=csv_rows(folder/'images.csv')
    summary=read(folder/'summary.json')
    assert not set(train_names)&set(summary['names'])
    old=load(root/'z-hard/fit/student.pt')
    models=[old,old,load(path/'control/actor.pt'),load(path/'joint/actor.pt')]
    sf=load(path/'swap/hold.pt')
    joint=load(path/'evaluate/hold.pt')
    counts,errors,deltas=0,[],[]
    measurements=[]
    for n in range(16,24):
        im=load(root/'z-pilot/result/raw'/f'{n}.pt')
        az=load(root/'z-residual/observations'/f'{n}.pt')
        history=Counter()
        assert im['name']==summary['names'][n-16] and im['fold']=='hold'
        baseline=last=0.
        for t,row in enumerate(im['rows']):
            idx=(n-16)*16+t
            state=states[idx]
            assert int(state['step'])==t+1 and state['name']==im['name']
            assert row['last']==last
            dist=baseline-row['truth'][:,1].double().numpy()
            total=last-row['truth'][:,0].double().numpy()
            r0=az['rows'][t]
            alternatives=[(row['x'],r0['gain'][0],r0['price_gain'])]
            for obs in (sf[idx],sf[idx],joint[idx]):
                assert torch.equal(row['keys'],obs['keys'])
                assert obs['name']==im['name'] and obs['step']==t+1
                alternatives.append((obs['x'],obs['gain'],obs['price']))
            metrics=[]
            for tag,net,(x,estimated,price) in zip('ASFJ',models,alternatives):
                z=x.double().numpy()
                assert np.max(np.abs(z[:,[19,20]]))<8
                reconstructed=-5*np.sinh(z[:,20])-.2*np.sinh(z[:,19])
                pred=estimated.double().numpy()
                errors.append(float(np.max(abs(pred-reconstructed))))
                assert errors[-1]<.003
                signs=lambda a:(a>EPS).astype(int)-(a < -EPS).astype(int)
                accuracy=float(np.mean(signs(pred)==signs(dist)))
                mae=float(np.mean(abs(pred-dist)))
                scores=forward(net,x)
                choice=int(scores.argmax())
                edit=int(scores[1:].argmax())+1
                direct=int(np.argmax(np.r_[0.,pred+price.double().numpy()]))
                real=total[choice-1] if choice else 0.
                coord,d=row['keys'][choice-1].tolist() if choice else (-1,0)
                bad=bool(history[coord]*d<0 and real < -EPS)
                check=dict(choice=choice,coord=coord,sign=d,edit=edit,edit_gain=total[edit-1],gain=real,
                           harm=int(real < -EPS),noop=int(not choice),bad_undo=int(bad),
                           undo_loss=-real if bad else 0.,gate=real-total[edit-1],
                           accuracy=accuracy,mae=mae,direct=direct)
                for k,v in check.items():
                    assert abs(float(state[tag+'_'+k])-v)<1.e-8,(tag,k,idx)
                metrics.append([real,total[edit-1],real-total[edit-1],accuracy,mae,int(real < -EPS),
                                int(not choice),-real if bad else 0.,int(bad)])
                counts+=1
            measurements.append(metrics)
            if row['choice']>=0:
                take=row['choice']
                coord,d=row['zkeys'][take].tolist()
                last,baseline,_=row['zval'][take].tolist()
                history[coord]+=d
    assert counts==512
    data=np.asarray(measurements).reshape(8,16,4,9)
    indices=np.random.default_rng(122843).choice(8,(5000,8),replace=True)
    keys=['gain','edit_gain','gate','accuracy','mae','harm','noop','undo_loss','bad_undo']
    for stage,sl in [('all',slice(None)),('first',slice(1)),('early',slice(4)),
                     ('middle',slice(4,8)),('late',slice(8,16))]:
        arr=data[:,sl,:,:]
        s=arr.mean(axis=1)
        per_image=[r for r in images if r['stage']==stage]
        assert [r['name'] for r in per_image]==summary['names']
        for tag,k in enumerate('ASFJ'):
            for m,key in enumerate(keys):
                col=k+'_'+key
                if m>=5:
                    grouped=arr[:,:,tag,m].sum(1)
                    value=grouped.sum()
                else:
                    grouped=s[:,tag,m]
                    value=grouped.mean()
                close(np.array([float(r[col]) for r in per_image]),grouped)
                close(summary['stages'][stage][col],value)
        for pair,stats in summary['paired'][stage].items():
            d=s[:,'ASFJ'.index(pair[0])]-s[:,'ASFJ'.index(pair[1])]
            for m,key in enumerate(keys[:-1]):
                ref=stats[key]
                rng=np.quantile(d[:,m][indices].mean(1),[.025,.975])
                close(rng,[ref['lo'],ref['hi']])
                deltas.append(abs(d[:,m].mean()-ref['mean']))
    assert max(deltas)<1.e-8
    return dict(images=8,states=128,candidates=18432,verified_decisions=counts,
                max_distortion_inversion_error=max(errors),max_paired_error=max(deltas))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--eval',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    assert __debug__
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root=a.results
    path=root/'z-split'
    data,model,order=labels(root)
    report=dict(status='PASS',train_images=16,train_states=223,teacher_candidates=32112,
                seed=122843,updates_each=280,source=sha(Path(__file__)))
    for stage in ('control','joint'):
        report[stage]=trace_check(path,stage,data,model,order)
    gap=float((load(path/'joint/first.pt')-load(path/'control/first.pt')).abs().max())
    assert gap<.001 and gap==read(path/'joint/manifest.json')['first_score_gap']
    report['first_score_gap']=gap
    report['parameter_changes']=changes(root)
    report['hold']=audit_hold(root,a.eval or path/'eval',data['names'])
    (a.out or path/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('PASS 32112 training labels, 17840 mined negatives, 4 x 128 decisions, 5 sets of paired intervals')
    print('First logit gap',gap,'hold',report['hold'])


if __name__=='__main__':
    main()
