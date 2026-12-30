"""Independent audit of cached Z data, online selection and frozen decisions."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from response_policy import ResponseActor


def load(p):
    return torch.load(p, weights_only=True, map_location='cpu')


def table(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(x, y, tol=1.e-6):
    assert abs(float(x)-float(y)) <= tol, (x,y)


def mining_audit(path, gains, undo):
    """Reconstruct all loss terms from scores before each update, without optimizer calls."""
    meta = json.loads((path/'fit.json').read_text())
    assert meta['seed']==122843 and meta['updates']==280 and len(meta['history'])==40
    assert meta['mining_sha256']==sha(path/'mining.pt')
    assert meta['weights_sha256']==sha(path/'student.pt')
    saved = load(path/'mining.pt')
    scores = saved['scores'].double().numpy()
    choices = saved['chosen'].numpy()-1
    assert scores.shape==(40,223,145) and choices.shape==(40,223)
    torch.manual_seed(meta['seed'])
    initial = ResponseActor()
    h = hashlib.sha256()
    for _ in range(40):
        h.update(torch.randperm(223).numpy().tobytes())
    assert h.hexdigest()==meta['batches_sha256']
    rows = np.arange(223)
    best = gains.argmax(1)
    loss_logs = []
    seen = np.zeros_like(gains,dtype=int)
    for epoch,(s,c,log) in enumerate(zip(scores,choices,meta['history']),1):
        assert (c>=0).all() and (gains[rows,c] < -1.e-4).all()
        residual = s[:,1:] - s[:,:1] - np.arcsinh(gains)
        worst = np.where(gains < -1.e-4, residual, -np.inf).max(axis=1)
        np.testing.assert_allclose(residual[rows,c], worst, atol=4.e-6,rtol=0)
        ce = (np.logaddexp.reduce(s,axis=1)-s[rows,best+1]).mean()
        gaps = np.maximum(0,np.stack([-residual[rows,best],worst],1))
        rank = np.where(gaps<=1.,gaps**2/2,gaps-.5).mean()
        for expected,k in [(ce,'ce'),(rank,'rank'),(ce+rank,'total')]:
            check(expected,log[k],3.e-6)
        assert epoch*7==log['updates'] and epoch==log['epoch']
        assert int((gaps[:,0]>0).sum())==log['active_positive']
        assert int((gaps[:,1]>0).sum())==log['active_negative']
        seen[rows,c] += 1
        loss_logs.append(dict(epoch=epoch, ce=float(ce), rank=float(rank),
            active=int((worst>0).sum()), reverse=int(undo[rows,c].sum()),
            mean_true_gain=float(gains[rows,c].mean()),
            above_noop=int((s[rows,c+1]>s[:,0]).sum()),
            highest_scored_harmful=int((c==np.where(gains < -1.e-4,s[:,1:],-np.inf).argmax(1)).sum())))
    return seen, loss_logs


@torch.no_grad()
def run(results, out):
    root, pilot = results/'z-hard', results/'z-pilot/result'
    models = {}
    for tag,loc in [('ce','z-align'),('dense','z-dense'),('hard','z-hard')]:
        net = ResponseActor()
        net.load_state_dict(load(results/loc/'fit/student.pt'))
        models[tag] = net.eval()
    data = table(root/'eval/states.csv')
    paired = {(r['name'],int(r['step'])):r for r in data}
    assert len(data)==len(paired)==351
    saved_bases = {(r['name'],int(r['step'])):r for r in table(results/'z-dense/eval/states.csv')}
    training_g, training_undo, seen, reversals, selected = [],[],[],[],[]
    for i in range(24):
        filename = f'{i:02}.pt'
        raw = load(pilot/'raw'/filename)
        name,fold = raw['name'],raw['fold']
        if fold=='fit':
            teacher = load(results/'z-align/values'/filename)
            assert teacher['name']==name
        qdiff, last_touched = Counter(), {}
        parent, prev_obj = 0.,0.
        for t,s in enumerate(raw['rows'],1):
            check(parent,s['last'])
            if fold=='hold' or t-1 in teacher['rows']:
                seen.append((name,t))
                r = paired[name,t]
                assert r['fold']==fold and s['valid'].all()
                val = s['truth'] if fold=='hold' else teacher['rows'][t-1]
                rate = val[:,2]
                j = val[:,1]+.075*rate+.30*(rate+2).relu()+1.8*(rate-8).relu()
                torch.testing.assert_close(j,val[:,0],rtol=1.e-6,atol=1.e-6)
                gains = parent-val[:,0].double().numpy()
                assert int(r['target'])==int(gains.argmax())+1
                check(r['oracle'],gains.max())
                keys = s['keys'].tolist()
                undo = np.array([qdiff[k]*d<0 for k,d in keys])
                explicit = (s['x'][:,1] > 1.).numpy()
                assert (undo==explicit).all()
                if fold=='fit':
                    training_g.append(gains)
                    training_undo.append(undo)
                for a in np.flatnonzero(undo).tolist():
                    k,d = keys[a]
                    reversals.append(dict(name=name,fold=fold,step=t,choice=a+1,coord=k,sign=d,
                        last_touched=last_touched[k],prior_delta=qdiff[k],
                        proxy_gain=-float(s['rule'][a]),gain=float(gains[a]),
                        selected=int(int(r['hard_choice'])==a+1),
                        row_index=len(training_g)-1 if fold=='fit' else -1))
                for tag,net in models.items():
                    score = net(s['x'][None],s['valid'][None])[0]
                    chosen = int(score.argmax())
                    edit = int(score[1:].argmax())
                    assert chosen == int(r[tag+'_choice']) and edit+1==int(r[tag+'_edit_choice'])
                    value = float(gains[chosen-1]) if chosen else 0.
                    bad = bool(chosen and undo[chosen-1] and value < -1.e-4)
                    if tag!='hard':
                        assert chosen==int(saved_bases[name,t][tag+'_choice'])
                        check(saved_bases[name,t][tag+'_gain'],value)
                    for metric, expected in [('gain',value),('edit_gain',gains[edit]),
                            ('gate',value-gains[edit]),('undo_loss',-value if bad else 0.),
                            ('noop',int(not chosen)),('bad_undo',int(bad)),
                            ('positive',int(value>1.e-4)),('harm',int(value < -1.e-4)),
                            ('opt',int(value>=gains.max()-1.e-6))]:
                        check(r[tag+'_'+metric],expected)
                    if fold=='hold':
                        k,d = keys[edit]
                        full,roi = s['x'][edit,[19,20]].tolist()
                        assert abs(full)<8 and abs(roi)<8
                        obj_hat = -5*math.sinh(roi) - .2*math.sinh(full)
                        obj = prev_obj-float(val[edit,1])
                        proxy = -float(s['rule'][edit])
                        selected.append(dict(name=name,step=t,model=tag,choice=chosen,
                            edit=edit+1,edit_coord=k,edit_sign=d,prior_delta=qdiff[k],
                            last_touched=last_touched.get(k,0),reverse=int(undo[edit]),
                            margin=float(score[edit+1]-score[0]),estimated_distortion=obj_hat,
                            estimated_price=proxy-obj_hat,proxy_gain=proxy,
                            measured_distortion=obj,context_price=float(gains[edit])-obj,
                            edit_gain=float(gains[edit]),chosen_gain=value))
                check(r['delta'],float(r['hard_gain'])-float(r['ce_gain']))
                check(r['delta'],float(r['edit_delta'])+float(r['gate_delta']))
            if s['choice']>=0:
                k,d = s['zkeys'][s['choice']].tolist()
                qdiff[k] += d
                last_touched[k] = t
                parent,prev_obj,_ = s['zval'][s['choice']].tolist()
    assert seen==list(paired) and len(selected)==384
    train_g = np.stack(training_g)
    train_rev = np.stack(training_undo)
    freq, epochs = mining_audit(root/'fit', train_g, train_rev)
    for r in reversals:
        ix = r.pop('row_index')
        r['times_mined'] = int(freq[ix,r['choice']-1]) if ix>=0 else None
    assert freq.sum()==8920 and freq[train_g>=-1.e-4].sum()==0
    report = dict(states=len(data), mining=dict(count=int(freq.sum()),distinct=int((freq>0).sum()),
                  reverse=int(freq[train_rev].sum()),distinct_reverse=int((freq[train_rev]>0).sum()),
                  active_gap=sum(r['active'] for r in epochs)), reverse={}, stages={})
    for split in ('fit','hold'):
        rev = [r for r in reversals if r['fold']==split]
        report['reverse'][split] = dict(n=len(rev),harm=sum(r['gain'] < -1.e-4 for r in rev),
            selected=sum(r['selected'] for r in rev), proxy_max=max(r['proxy_gain'] for r in rev),
            positive_proxy=sum(r['proxy_gain']>0 for r in rev))
    edge = report['reverse']['fit']['proxy_max']
    beyond = [r for r in reversals if r['fold']=='hold' and r['proxy_gain']>edge]
    picked = [r for r in beyond if r['selected']]
    report['reverse']['above_training_max'] = dict(
        count=len(beyond), images=dict(Counter(r['name'] for r in beyond)),
        selected=len(picked), selected_images=dict(Counter(r['name'] for r in picked)),
        min_selected=min((r['proxy_gain'] for r in picked),default=None),
        loss=-sum(min(0,r['gain']) for r in picked))
    hold = [r for r in data if r['fold']=='hold']
    changes = sorted([r for r in hold if r['ce_choice']!=r['hard_choice']],key=lambda r:float(r['delta']))
    summary = json.loads((root/'eval/summary.json').read_text())
    for label,lo,hi in [('all',1,16),('1-4',1,4),('5-8',5,8),('9-16',9,16)]:
        rows = [r for r in hold if lo<=int(r['step'])<=hi]
        stats = summary['hold'][label]
        obs = [r for r in selected if lo<=r['step']<=hi]
        delta = np.array([float(r['delta']) for r in rows]).reshape(8,hi-lo+1).mean(1)
        check(delta.mean(),stats['delta'])
        draws = np.random.default_rng(122843).choice(delta,size=(5000,8),replace=True)
        ci = np.percentile(draws.mean(1),[2.5,97.5])
        np.testing.assert_allclose(ci, summary['paired'][label]['delta']['ci95'],atol=1.e-8)
        piece = dict(delta=delta.tolist(), ci95=ci.tolist(), totals={})
        for tag in models:
            trial = [s for s in obs if s['model']==tag]
            values = [s['chosen_gain'] for s in trial]
            harmful = [v for v in values if v < -1.e-4]
            errors = [s for s in trial if s['chosen_gain'] < -1.e-4]
            wrong_sign = [s for s in errors if s['estimated_distortion']>0>s['measured_distortion']]
            wrong = [s for s in trial if s['reverse'] and s['chosen_gain'] < -1.e-4]
            weight = -sum(s['chosen_gain'] for s in wrong)
            check(np.mean(values),stats[tag+'_gain'])
            check(np.mean([s['edit_gain'] for s in trial]),stats[tag+'_edit_gain'])
            check(len(harmful),stats[tag+'_harm'])
            check(len(wrong),stats[tag+'_bad_undo'])
            check(weight,stats[tag+'_undo_loss'])
            per_key = Counter()
            for s in wrong:
                per_key[s['name']+'/'+str(s['edit_coord'])] -= s['chosen_gain']
            piece['totals'][tag] = dict(mean_harm=-float(np.mean(harmful)) if harmful else None,
                positive_sum=sum(v for v in values if v>1.e-4),undo_loss=weight,
                other_loss=-sum(harmful)-weight,
                by_key=dict(per_key),undo_distortion_sign_errors=sum(s['estimated_distortion']>0>s['measured_distortion'] for s in wrong),
                harmful_distortion_sign_errors=len(wrong_sign),
                loss_with_wrong_distortion_sign=-sum(s['chosen_gain'] for s in wrong_sign),
                distortion_mae_harmful=float(np.mean([abs(s['estimated_distortion']-s['measured_distortion']) for s in errors])) if errors else None,
                rate_term_mae_harmful=float(np.mean([abs(s['estimated_price']-s['context_price']) for s in errors])) if errors else None)
        report['stages'][label] = piece
    out.mkdir(exist_ok=False)
    save(out/'mining.csv',epochs)
    save(out/'reverse.csv',reversals)
    save(out/'choices.csv',selected)
    save(out/'changed.csv',changes)
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('PASS 351 states, three frozen decisions per state, 8920 mining selections and 40 loss records')
    print(report['mining'],report['reverse'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args.results,args.out)
