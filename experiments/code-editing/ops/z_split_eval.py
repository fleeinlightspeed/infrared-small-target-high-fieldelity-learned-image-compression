"""Re-evaluate the four locked policies on the common signed Z candidates, CPU only."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from response_policy import ResponseActor
import z_residual_eval as prev
from z_residual_eval import EPS, load, digest, read, write, mean, prefix, direction, decision

TAGS=('A','S','F','J')
STAGES=dict(all=(1,16),early=(1,4),middle=(5,8),late=(9,16),first=(1,1))
PAIRS=('SA','FS','JF','FA','JA','JS')
AVERAGES=('gain','edit_gain','gate','accuracy','mae','direct_gain','regret','bias','edit_rank')
COUNTS=('harm','noop','positive','bad_undo','undo_loss','loss','positive_sum','optimum',
        'edit_harm','missed','avoided','false_positive','false_negative','correct')


def read_json(p):
    return json.loads(p.read_text())


def verify_inputs(root):
    prev.verify(root)
    path=root/'z-split'
    protocol=digest(path/'PROTOCOL.md')
    assert protocol=='6a814690da540b73c02331089cfe7d3939d2b6535f0664f998b3a7db7d02c717'
    manifest={}
    for phase in ('swap','check','control','joint','evaluate'):
        assert (path/(phase+'.status')).read_text().strip()=='0'
        meta=read_json(path/phase/'manifest.json')
        assert meta['protocol']==protocol and meta['mode']==phase
        assert meta['syntheses']==meta['entropy_coding']==0
        assert meta['stream']==digest(Path(__file__).with_name('z_split_stream.py'))
        assert meta['split']==digest(root/'reduced-followup/split/proxy.pt')
        assert meta['delta']==digest(root/'reduced-followup/delta/delta.pt')
        for name,h in meta['outputs'].items():
            assert digest(path/phase/name)==h,(phase,name)
        for name,h in meta['inputs'].items():
            assert digest(root/'z-pilot/result/raw'/name)==h
        if phase in ('check','control','joint'):
            assert meta['fold']=='fit' and set(meta['inputs'])==set(meta['labels'])=={f'{i:02}.pt' for i in range(16)}
            for name,h in meta['labels'].items():
                assert digest(root/'z-align/values'/name)==h
            assert meta['trainer']==digest(Path(__file__).with_name('z_split_train.py'))
            assert meta['hard']==digest(Path(__file__).with_name('z_hard_fit.py'))
        else:
            assert meta['fold']=='hold' and meta['labels']=={} and meta['states']==128
            assert set(meta['inputs'])=={f'{i:02}.pt' for i in range(16,24)}
        manifest[phase]=meta
    assert manifest['swap']['actor']==digest(root/'z-hard/fit/student.pt')
    assert manifest['swap']['estimator']==manifest['swap']['split']
    assert manifest['evaluate']['estimator']==manifest['joint']['outputs']['split.pt']
    assert manifest['evaluate']['actor']==manifest['joint']['outputs']['actor.pt']
    assert manifest['check']['updates']==0
    for phase in ('control','joint'):
        log=manifest[phase]
        for k in ('initial','seed','batches','target','split','labels','inputs'):
            assert log[k]==manifest['check'][k]
        assert log['frozen_input_sha']==manifest['check']['outputs']['inputs.pt']
        assert len(log['history'])==40 and log['updates']==280
    return manifest


def net(path):
    m=ResponseActor()
    m.load_state_dict(load(path))
    return m.eval().requires_grad_(False)


def inspect(net,features,mask,pred,price,truth,total,keys,hist):
    logits=net(features[None],mask[None])[0].double().numpy()
    assert logits.shape==(145,) and np.isfinite(logits).all() and np.isfinite(pred+price).all()
    choice=int(logits.argmax())
    edit=int(logits[1:].argmax()+1)
    direct=int(np.r_[0.,pred+price].argmax())
    gain=float(total[edit-1])
    record=decision(choice,total,keys,hist)
    v=record['gain']
    signs=direction(pred)==direction(truth)
    record.update(positive_sum=max(0.,v),regret=float(max(total)-v),
        optimum=int(v>=max(total)-EPS),edit=edit,edit_gain=gain,edit_harm=int(gain < -EPS),
        edit_rank=1+int((total>gain+EPS).sum()),gate=v-gain,
        missed=int(not choice and gain>EPS),avoided=int(not choice and gain < -EPS),
        margin=float(logits[edit]-logits[0]),direct=direct,direct_gain=float(total[direct-1]) if direct else 0.,
        accuracy=float(signs.mean()),mae=float(abs(pred-truth).mean()),bias=float((pred-truth).mean()),
        false_positive=int(((pred>EPS)&(truth < -EPS)).sum()),
        false_negative=int(((pred < -EPS)&(truth>EPS)).sum()),correct=int(signs.sum()),
        est_dist=float(pred[edit-1]),true_dist=float(truth[edit-1]),
        est_price=float(price[edit-1]),true_price=float(total[edit-1]-truth[edit-1]))
    return record


@torch.no_grad()
def evaluate(root):
    folder=root/'z-split'
    old=net(root/'z-hard/fit/student.pt')
    models={'A':old,'S':old,'F':net(folder/'control/actor.pt'),'J':net(folder/'joint/actor.pt')}
    frozen,joint=[load(folder/k/'hold.pt') for k in ('swap','evaluate')]
    assert len(frozen)==len(joint)==128
    past=read(root/'z-residual/eval/states.csv')
    rows,changes=[],[]
    for k in range(16,24):
        ref=load(root/'z-pilot/result/raw'/f'{k}.pt')
        observed=load(root/'z-residual/observations'/f'{k}.pt')
        name=ref['name']
        assert ref['fold']=='hold' and name==observed['name']
        prior,objective=0.,0.
        hist=Counter()
        for t,r in enumerate(ref['rows'],1):
            i=len(rows)
            a=observed['rows'][t-1]
            s,j=frozen[i],joint[i]
            assert r['last']==prior and objective==a['parent_obj'] and r['valid'].all()
            assert name==s['name']==j['name']==past[i]['name'] and t==s['step']==j['step']==int(past[i]['step'])
            assert all(torch.equal(r['keys'],z['keys']) for z in (a,s,j))
            keys=r['keys'].tolist()
            assert len(keys)==len({u for u,v in keys})==144
            truth=objective-r['truth'][:,1].double().numpy()
            total=prior-r['truth'][:,0].double().numpy()
            assert total.max()>EPS
            row=dict(name=name,step=t,oracle=float(total.max()))
            for tag,m in models.items():
                if tag=='A':
                    x,gd,pr=r['x'],a['gain'][0],a['price_gain']
                else:
                    item=j if tag=='J' else s
                    x,gd,pr=item['x'],item['gain'],item['price']
                assert x.shape==(144,28) and torch.isfinite(x).all() and x.abs().max()<=8
                assert torch.equal(r['x'][:,1:9],x[:,1:9])
                res=inspect(m,x,r['valid'],gd.double().numpy(),pr.double().numpy(),truth,total,keys,hist)
                prefix(row,tag,res)
            assert row['A_choice']==int(past[i]['actor_A_choice']) and row['A_gain']==float(past[i]['actor_A_gain'])
            assert row['S_choice']==s['choice'] and row['J_choice']==j['choice']
            assert row['S_mae']==row['F_mae']
            for pair in PAIRS:
                to,base=pair
                field=lambda tag,key:row[tag+'_'+key]
                row[pair+'_change']=field(to,'gain')-field(base,'gain')
                row[pair+'_same']=int(field(to,'choice')==field(base,'choice'))
                if not row[pair+'_same']:
                    line=dict(name=name,step=t,comparison=pair,change=row[pair+'_change'])
                    for label,tag in [('before',base),('after',to)]:
                        prefix(line,label,{key:field(tag,key) for key in
                                ('choice','coord','sign','gain','harm','bad_undo','noop','edit_gain')})
                    changes.append(line)
            rows.append(row)
            if r['choice']>=0:
                take=r['choice']
                index,d=r['zkeys'][take].tolist()
                hist[index]+=d
                prior,objective,_=r['zval'][take].tolist()
    assert len(rows)==128
    return rows,changes


def aggregate(rows):
    out=dict(states=len(rows),candidates=len(rows)*144,oracle=mean(rows,'oracle'))
    for tag in TAGS:
        for key in AVERAGES:
            out[tag+'_'+key]=mean(rows,tag+'_'+key)
        for key in COUNTS:
            out[tag+'_'+key]=sum(r[tag+'_'+key] for r in rows)
        assert abs(out[tag+'_gain']*len(rows)-out[tag+'_positive_sum']+out[tag+'_loss'])<1.e-6
    for pair in PAIRS:
        diff=np.asarray([v[pair+'_change'] for v in rows])
        prefix(out,pair,dict(change=float(diff.mean()),same=sum(r[pair+'_same'] for r in rows),
            better=int((diff>EPS).sum()),worse=int((diff < -EPS).sum())))
    return out


def paired(items,idx):
    out={}
    for pair in PAIRS:
        to,base=pair
        data={}
        for key in ['gain','edit_gain','gate','mae','accuracy','harm','undo_loss','noop','loss','positive_sum']:
            d=np.array([r[to+'_'+key]-r[base+'_'+key] for r in items],dtype=float)
            if key in COUNTS:
                d/=items[0]['states']
            lower,upper=np.percentile(d[idx].mean(axis=1),[2.5,97.5])
            loo=(d.sum()-d)/(len(d)-1)
            data[key]=dict(mean=float(d.mean()),lo=float(lower),hi=float(upper),
                           positive_images=int((d>1.e-9).sum()),negative_images=int((d < -1.e-9).sum()),
                           loo_min=float(loo.min()),loo_max=float(loo.max()))
        assert abs(data['gain']['mean']-data['edit_gain']['mean']-data['gate']['mean'])<1.e-6
        out[pair]=data
    return out


def summarize(rows):
    names=list(dict.fromkeys(r['name'] for r in rows))
    assert len(names)==8
    indices=np.random.default_rng(122843).integers(0,8,(5000,8))
    images=[]
    report=dict(stages={},paired={},names=names,resamples=5000,seed=122843,
        code=digest(Path(__file__)),numpy=np.__version__,torch=str(torch.__version__))
    for stage,(lo,hi) in STAGES.items():
        rs=[r for r in rows if lo<=r['step']<=hi]
        report['stages'][stage]=aggregate(rs)
        items=[dict(name=name,stage=stage,**aggregate([r for r in rs if r['name']==name])) for name in names]
        assert all(v['states']==(hi-lo+1) for v in items)
        report['paired'][stage]=paired(items,indices)
        images.extend(items)
    return images,report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    assert __debug__
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    manifest=verify_inputs(a.results)
    rows,changes=evaluate(a.results)
    images,report=summarize(rows)
    report['manifest_sha']={k:digest(a.results/'z-split'/k/'manifest.json') for k in manifest}
    out=a.out or a.results/'z-split/eval'
    out.mkdir(exist_ok=True,parents=True)
    write(out/'states.csv',rows)
    write(out/'changes.csv',changes)
    write(out/'images.csv',images)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('PASS 4 policies, 128 paired decisions, 18432 cached candidates')
    for stage in ('all','late'):
        print(stage,'gain, harm, noop, undo, undo_loss, edit_gain, accuracy, mae')
        s=report['stages'][stage]
        for g in TAGS:
            print(g,*(round(s[g+'_'+k],5) for k in ('gain','harm','noop','bad_undo',
                  'undo_loss','edit_gain','accuracy','mae')))
        print('J-F',report['paired'][stage]['JF']['gain'])
        print('J-A',report['paired'][stage]['JA']['gain'])


if __name__=='__main__':
    main()
