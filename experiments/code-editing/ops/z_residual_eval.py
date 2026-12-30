"""Read-only evaluation of signed distortion on the previously fixed Z candidate pool."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from response_policy import ResponseActor

EPS = 1.e-4
GROUPS = ('A','B','C')
STAGES = {'all':(1,16),'early':(1,4),'middle':(5,8),'late':(9,16)}
READERS = ('direct','actor')
PREVIOUS = {
    'z-hard/fit/student.pt':'1b46659e87c1febf8894bcbbac2239dcb9365fd8de90a6459b1581c1dba11f41',
    'z-hard/eval/states.csv':'31242027ac19c441a2d3ce8cc8eb0f8010667688af62b7fd401d88dda841fdcd',
    'z-hard/audit/choices.csv':'5a5833b5b73f5f8d87a4098b6b9abf75a5e713b24c41732f7006296923cb68dc',
    'z-pilot/result/fit/states.csv':'1f306aa86e8686a1bf5c31a708f1f3852d44dc562a8c859070721bde3ee90224',
}


def load(path):
    return torch.load(path,weights_only=True,map_location='cpu')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def direction(x):
    return np.where(x>EPS,1,np.where(x < -EPS,-1,0))


def decision(idx, truth, keys, past):
    coord, sign = keys[idx-1] if idx else (-1,0)
    gain = float(truth[idx-1]) if idx else 0.
    harmful = gain < -EPS
    undo = harmful and past[coord]*sign<0
    return dict(choice=idx,coord=coord,sign=sign,gain=gain,harm=int(harmful),
                noop=int(idx==0),positive=int(gain>EPS),bad_undo=int(undo),
                undo_loss=-gain if undo else 0.,loss=-gain if harmful else 0.)


def prefix(row, label, fields):
    row.update({label+'_'+k:v for k,v in fields.items()})


def verify(root):
    folder = root/'z-residual'
    plan = json.loads((folder/'observations/plan.json').read_text())
    assert plan['protocol']==digest(folder/'PROTOCOL.md')
    assert plan['source']==digest(Path(__file__).with_name('z_residual_collect.py'))
    assert plan['pilot_plan']==digest(root/'z-pilot/result/raw/plan.json')
    assert (plan['states'],plan['distinct'],plan['parent_syntheses'],
            plan['candidate_syntheses'],plan['prior_parents'])==(128,124,124,0,0)
    for p,v in PREVIOUS.items():
        assert digest(root/p)==v,p
    for key,path in [('pilot_inputs','z-pilot/result/raw'),('measurements','z-residual/observations')]:
        assert set(plan[key])=={f'{i}.pt' for i in range(16,24)}
        for f,sha in plan[key].items():
            assert digest(root/path/f)==sha
    return plan


@torch.no_grad()
def evaluate(root,plan):
    actor = ResponseActor()
    actor.load_state_dict(load(root/'z-hard/fit/student.pt'))
    actor.eval()
    old = {(r['name'],int(r['step'])):r for r in read(root/'z-hard/eval/states.csv') if r['fold']=='hold'}
    audit = {(r['name'],int(r['step'])):r for r in read(root/'z-hard/audit/choices.csv') if r['model']=='hard'}
    direct = {(r['name'],int(r['step'])+1):r for r in read(root/'z-pilot/result/fit/states.csv') if r['fold']=='hold'}
    assert len(old)==len(audit)==len(direct)==128
    states, fixed, candidates = [],[],[]
    for file in sorted(plan['measurements']):
        obs = load(root/'z-residual/observations'/file)
        raw = load(root/'z-pilot/result/raw'/file)
        name = raw['name']
        assert name == obs['name'] and raw['fold']=='hold'
        assert len(raw['rows'])==len(obs['rows'])==16
        previous = objective = 0.
        past = Counter()
        for t,(ref,r) in enumerate(zip(raw['rows'],obs['rows']),1):
            key = (name,t)
            prior,chosen = old[key], audit[key]
            assert t==r['step']==ref['step']+1 and previous==ref['last'] and objective==r['parent_obj']
            assert torch.equal(ref['keys'],r['keys']) and ref['valid'].all()
            keys = ref['keys'].tolist()
            assert len(keys)==len({k[0] for k in keys})==144
            real = objective-ref['truth'][:,1].double().numpy()
            total = previous-ref['truth'][:,0].double().numpy()
            scores = r['gain'].double().numpy()
            rate = r['price_gain'].double().numpy()
            assert scores.shape==(3,144) and np.isfinite(scores).all()
            assert np.isfinite(real).all() and (total>EPS).any()
            correct = direction(scores)==direction(real)
            err = np.abs(scores-real)
            row = dict(name=name,step=t,fresh=int(r['fresh']),parent=r['parent'],
                       parent_gap=r['replay_obj']-objective,oracle=float(max(0,total.max())),
                       x_gap=r['max_x'],rule_gap=r['max_rule'],projection_gap=float(r['projection_error'].max()))
            for i,g in enumerate(GROUPS):
                prefix(row,g,dict(mae=float(err[i].mean()),accuracy=float(correct[i].mean()),
                           right=int(correct[i].sum()),bias=float((scores[i]-real).mean()),
                           false_positive=int(((scores[i]>EPS)&(real < -EPS)).sum()),
                           false_negative=int(((scores[i] < -EPS)&(real>EPS)).sum())))
                j = int(np.r_[0.,scores[i]+rate].argmax())
                u = int(actor(r['x'][i:i+1],ref['valid'][None])[0].argmax())
                for reader,idx in zip(READERS,(j,u)):
                    prefix(row,reader+'_'+g,decision(idx,total,keys,past))
            for tag,k0 in [('direct','proxy'),('actor','hard')]:
                reference = prior if tag=='actor' else direct[key]
                assert row[tag+'_A_choice']==int(reference[k0+'_choice']), (key,tag,row[tag+'_A_choice'],reference[k0+'_choice'])
                assert row[tag+'_A_gain']==float(reference[k0+'_gain'])
            assert row['actor_A_bad_undo']==int(prior['hard_bad_undo'])
            idx = row['actor_A_choice']
            if idx:
                j=idx-1
                assert idx==int(chosen['choice'])==int(chosen['edit'])
                assert real[j]==float(chosen['measured_distortion'])
                wrong62 = bool(row['actor_A_harm'] and float(chosen['estimated_distortion'])>EPS and real[j] < -EPS)
                assert int(direction(scores[0,j]))==int(direction(float(chosen['estimated_distortion'])))
                entry = dict(name=name,step=t,choice=idx,coord=keys[j][0],sign=keys[j][1],
                    harm=row['actor_A_harm'],bad_undo=row['actor_A_bad_undo'],prior_wrong=int(wrong62),
                    special=int(name=='000593.png' and keys[j][0]==52057 and row['actor_A_bad_undo']),
                    total_gain=float(total[j]),D=float(real[j]),price_gain=float(rate[j]))
                for i,g in enumerate(GROUPS):
                    entry[g]=float(scores[i,j])
                    entry[g+'_correct']=int(correct[i,j])
                    entry[g+'_abs_error']=float(err[i,j])
                fixed.append(entry)
            for j,(coord,sign) in enumerate(keys):
                candidates.append(dict(name=name,step=t,choice=j+1,coord=coord,sign=sign,
                    A=float(scores[0,j]),B=float(scores[1,j]),C=float(scores[2,j]),D=float(real[j]),
                    price_gain=float(rate[j]),total_gain=float(total[j]),actor_A=int(j+1==idx)))
            states.append(row)
            if ref['choice']>=0:
                k = ref['choice']
                pos,delta = ref['zkeys'][k].tolist()
                past[pos]+=delta
                previous,objective,_ = ref['zval'][k].tolist()
    assert len(states)==128 and len(candidates)==18432 and len(fixed)==127
    assert [sum(v[x] for v in fixed) for x in ('harm','prior_wrong','bad_undo','special')]==[68,62,15,12]
    return states,fixed,candidates


def mean(rs, key):
    return float(np.mean([r[key] for r in rs]))


def aggregate(rs):
    item = dict(states=len(rs),candidates=144*len(rs),oracle=mean(rs,'oracle'))
    for g in GROUPS:
        for k in ('mae','accuracy','bias'):
            item[g+'_'+k] = mean(rs,g+'_'+k)
        for k in ('right','false_positive','false_negative'):
            item[g+'_'+k] = sum(r[g+'_'+k] for r in rs)
        for reader in READERS:
            label=reader+'_'+g+'_'
            item[label+'gain']=mean(rs,label+'gain')
            for k in ('noop','harm','positive','bad_undo','undo_loss','loss'):
                item[label+k] = sum(r[label+k] for r in rs)
            delta = [s[label+'gain']-s[reader+'_A_gain'] for s in rs]
            item[label+'unchanged']=sum(r[label+'choice']==r[reader+'_A_choice'] for r in rs)
            item[label+'better']=int((np.array(delta)>EPS).sum())
            item[label+'worse']=int((np.array(delta) < -EPS).sum())
    return item


def paired(rows, indices):
    result={}
    for g,ref in [('B','A'),('C','B'),('C','A')]:
        for field in ('mae','accuracy','direct_@_gain','actor_@_gain'):
            def col(s):
                return field.replace('@',s) if '@' in field else s+'_'+field
            delta=np.array([r[col(g)]-r[col(ref)] for r in rows])
            lo,hi = np.percentile(delta[indices].mean(axis=1),[2.5,97.5])
            loo = (delta.sum()-delta)/(len(delta)-1)
            key = g+'-'+ref+'_'+field.replace('_@','')
            result[key] = dict(mean=float(delta.mean()),lo=float(lo),hi=float(hi),
                better_images=int((delta*(-1 if field=='mae' else 1) > 0).sum()),
                tied=int((delta==0).sum()),min_leave_one_out=float(loo.min()),max_leave_one_out=float(loo.max()))
    return result


def group_fixed(rs):
    group = dict(n=len(rs),D=mean(rs,'D'),total=mean(rs,'total_gain'))
    for g in GROUPS:
        def ok(v):
            return bool(v[g+'_correct'])
        prefix(group,g,dict(estimate=mean(rs,g),mae=mean(rs,g+'_abs_error'),
            correct=sum(ok(r) for r in rs),fixed=sum(ok(r) and not r['A_correct'] for r in rs),
            new_errors=sum(not ok(r) and r['A_correct'] for r in rs),
            favorable=sum(r[g]>EPS for r in rs),negative=sum(r[g] < -EPS for r in rs)))
    return group


def summarize(states,fixed):
    rng = np.random.default_rng(122843)
    samples = rng.integers(0,8,size=(5000,8))
    names = list(dict.fromkeys(r['name'] for r in states))
    assert len(names)==8
    stages, images, contrasts = {},[],{}
    for stage,(lo,hi) in STAGES.items():
        rows = [r for r in states if lo<=r['step']<=hi]
        by_image = [dict(name=name,stage=stage,**aggregate([r for r in rows if r['name']==name])) for name in names]
        assert all(r['states']==hi-lo+1 for r in by_image)
        images += by_image
        stages[stage]=aggregate(rows)
        contrasts[stage]=paired(by_image,samples)
    groups = {k:[r for r in fixed if r[k]] for k in ('harm','prior_wrong','bad_undo','special')}
    groups.update(all=fixed,others=[r for r in fixed if not r['prior_wrong']],
        other_wrong=[r for r in fixed if r['prior_wrong'] and not r['bad_undo']],
        prior_good=[r for r in fixed if r['total_gain']>EPS],
        late=[r for r in fixed if r['step']>=9])
    checks = {k:max(abs(r[k]) for r in states) for k in ('parent_gap','x_gap','rule_gap','projection_gap')}
    return images,dict(stages=stages,paired=contrasts,fixed={k:group_fixed(rs) for k,rs in groups.items()},
        max_abs=checks,seed=122843,resamples=5000,images=names,inputs=PREVIOUS,
        code_sha256=digest(Path(__file__)),torch=str(torch.__version__),numpy=np.__version__)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    assert __debug__
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    plan = verify(args.results)
    s,f,c = evaluate(args.results,plan)
    i,report = summarize(s,f)
    out=args.out or args.results/'z-residual/eval'
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in [('states',s),('fixed',f),('candidates',c),('images',i)]:
        write(out/(name+'.csv'),rows)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('PASS both historical policies on 128/128 states each, 18432 candidates, 127 fixed edits')
    for stage,r in report['stages'].items():
        print(stage,'MAE, accuracy, mean direct/actor gain')
        for g in GROUPS:
            print(g,*(round(r[k],6) for k in [g+'_mae',g+'_accuracy','direct_'+g+'_gain','actor_'+g+'_gain']))


if __name__=='__main__':
    main()
