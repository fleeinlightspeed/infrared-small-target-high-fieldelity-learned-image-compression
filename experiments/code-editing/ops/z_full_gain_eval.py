"""Replay three fixed student choices per Z parent and summarize paired outcomes on CPU."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from response_policy import ResponseActor
from z_residual_eval import EPS, digest, read, load, write, verify, decision, direction, prefix

GROUPS='ABC'
SPANS={'all':(1,16),'first':(1,1),'early':(1,4),'mid':(5,8),'late':(9,16)}
SEED=122844

def check(root):
    base=root/'z-full-gain'
    meta=json.loads((base/'records/manifest.json').read_text())
    assert (base/'collect.status').read_text().strip()=='0'
    old=verify(root)
    assert digest(base/'PROTOCOL.md')==meta['protocol']
    assert digest(Path(__file__).with_name('z_full_gain_collect.py'))==meta['code']
    assert digest(root/'z-residual/observations/plan.json')==meta['prior']
    assert digest(root/'z-residual/eval/states.csv')=='66f9524e93bfc1c488142d8fdc92918107bb1f5906b233d77f385725c04c5315'
    assert digest(root/'z-hard/fit/student.pt')==meta['student']
    assert old['pilot_inputs']==meta['inputs'] and old['measurements']==meta['prior_rows']
    assert meta['inputs'].keys()==meta['outputs'].keys() and len(meta['outputs'])==8
    for file,h in meta['outputs'].items():
        assert digest(base/'records'/file)==h
    assert (meta['synthesis'],meta['entropy_coding'],meta['weights_updated'])==(0,0,0)
    assert meta['states']==128 and len(meta['parent_digests'])==124
    return meta

def region(terms,area):
    # Per-state normalization before combining states, including overlapping masks.
    w=np.array([.8,.18,.02,0])
    mae,mse,bias=terms@w/(area@w)
    return dict(roi_mae=mae,roi_mse=mse,roi_bias=bias,full_mae=terms[0,3]/area[3],
                full_mse=terms[1,3]/area[3],core_mae=terms[0,0]/area[0])

@torch.no_grad()
def replay(root,meta):
    actor=ResponseActor()
    actor.load_state_dict(load(root/'z-hard/fit/student.pt'))
    actor.eval().requires_grad_(False)
    baseline={(v['name'],int(v['step'])):v for v in read(root/'z-residual/eval/states.csv')}
    states,times,changed=[],[],[]
    for file in sorted(meta['outputs']):
        z=load(root/'z-pilot/result/raw'/file)
        dat=load(root/'z-full-gain/records'/file)
        prev=load(root/'z-residual/observations'/file)
        name=z['name']
        assert z['fold']=='hold' and name==dat['name']==prev['name']
        assert len(z['rows'])==len(dat['rows'])==len(prev['rows'])==16
        area=dat['area'].double().numpy()
        assert area.shape==(4,) and area[-1]==65536
        last=parent=0.
        past=Counter()
        for t,(ref,r,old) in enumerate(zip(z['rows'],dat['rows'],prev['rows']),1):
            prior=baseline[name,t]
            assert ref['step']+1==r['t']==old['step']==t
            assert r['parent']==old['parent']==prior['parent']
            assert ref['last']==last and old['parent_obj']==parent
            assert torch.equal(r['keys'],ref['keys']) and ref['valid'].all()
            assert torch.equal(r['keys'],old['keys'])
            assert r['base']==(not any(past.values()))
            assert r['edited']==sum(v!=0 for v in past.values())
            assert r['edited']>=r['outside']
            total=last-ref['truth'][:,0].double().numpy()
            real=parent-ref['truth'][:,1].double().numpy()
            assert np.isfinite(real).all() and np.isfinite(total).all()
            keys=r['keys'].tolist()
            assert len(keys)==len({v[0] for v in keys})==144
            row=dict(name=name,step=t,base=int(r['base']),fresh=int(r['fresh']),parent=r['parent'],
                     edited=r['edited'],outside=r['outside'],max_offset=r['max_offset'],
                     parent_gap=r['parent_obj']-parent,oracle=max(0.,float(total.max())),
                     x_gap=r['x_gap'],rule_gap=r['rule_gap'],projection_gap=float(r['projection_error'].max()))
            for i,g in enumerate(GROUPS):
                scores=r['gain'][i].double().numpy()
                logits=actor(r['x'][i:i+1],ref['valid'][None])[0]
                idx=int(logits.argmax())
                chosen=decision(idx,total,keys,past)
                correct=direction(scores)==direction(real)
                pred=region(r['errors'][i].numpy(),area)
                dif=scores-real
                pred.update(accuracy=float(correct.mean()),right=int(correct.sum()),
                    false_positive=int(((scores>EPS)&(real < -EPS)).sum()),
                    false_negative=int(((scores < -EPS)&(real>EPS)).sum()),
                    distortion_mae=float(abs(dif).mean()),distortion_bias=float(dif.mean()),
                    logit_gap=float((logits-r['logits'][i]).abs().max()),
                    cuda_choice=int(r['logits'][i].argmax()),
                    cuda_gain=float(total[int(r['logits'][i].argmax())-1]) if int(r['logits'][i].argmax()) else 0.,
                    chosen_dist=float(real[idx-1]) if idx else 0.,
                    chosen_prediction=float(scores[idx-1]) if idx else 0.)
                prefix(row,g,dict(**pred,**chosen))
            assert row['A_choice']==int(prior['actor_A_choice'])
            assert row['A_gain']==float(prior['actor_A_gain'])
            assert row['A_right']==int(prior['A_right'])
            assert row['C_roi_mae']==row['C_full_mae']==0
            if r['base']:
                assert torch.equal(r['x'][0],r['x'][1])
                assert row['A_choice']==row['B_choice']
            for label,series in r['times'].items():
                assert len(series)==5 and min(series)>0
                times.append(dict(name=name,step=t,net=label,base=int(r['base']),
                                  median_ms=float(np.median(series)),**{f'ms{k+1}':v for k,v in enumerate(series)}))
            row['B_minus_A']=row['B_gain']-row['A_gain']
            states.append(row)
            if row['A_choice']!=row['B_choice']:
                changed.append({k:row[k] for k in ('name','step','A_coord','A_sign','A_gain','B_coord',
                       'B_sign','B_gain','B_minus_A','A_bad_undo','B_bad_undo','A_roi_mae','B_roi_mae')})
            if ref['choice']>=0:
                k=ref['choice']
                pos,delta=ref['zkeys'][k].tolist()
                past[pos]+=delta
                last,parent,_=ref['zval'][k].tolist()
    assert len(states)==128 and sum(r['fresh'] for r in states)==124
    return states,times,changed


AVG=['roi_mae','roi_mse','core_mae','full_mae','full_mse','roi_bias','accuracy','distortion_mae',
     'distortion_bias','gain','cuda_gain']
SUM=['right','false_positive','false_negative','harm','bad_undo','noop','positive','loss','undo_loss']

def aggregate(rs,g):
    d=dict(n=len(rs),candidates=len(rs)*144)
    for k in AVG:
        d[k]=float(np.mean([r[g+'_'+k] for r in rs]))
    for k in SUM:
        d[k]=sum(r[g+'_'+k] for r in rs)
    for k in ['roi','full']:
        d[k+'_rmse']=float(np.sqrt(d.pop(k+'_mse')))
    d['wrong_optimism']=sum(r[g+'_chosen_prediction']>EPS and r[g+'_chosen_dist'] < -EPS for r in rs)
    d['gpu_mismatch']=sum(r[g+'_cuda_choice']!=r[g+'_choice'] for r in rs)
    return d

def compare(rs,g,ref,span,counts,ids):
    rows=[]
    for field in ('gain','roi_mae','accuracy','distortion_mae','harm','full_mae','bad_undo'):
        diff=np.array([r[g+'_'+field]-r[ref+'_'+field] for r in rs])
        images=np.array([np.mean([v for r,v in zip(rs,diff) if r['name']==k]) for k in ids])
        assert len(rs)%len(ids)==0 and np.isclose(diff.mean(),images.mean())
        sims=counts@images/len(images)
        lo,hi=np.quantile(sims,[.025,.975])
        loo=(images.sum()-images)/(len(images)-1)
        j=int(np.abs(loo-images.mean()).argmax())
        rows.append(dict(span=span,contrast=g+'-'+ref,metric=field,mean=images.mean(),
                         lo=lo,hi=hi,loo_min=loo.min(),loo_max=loo.max(),influence=ids[j],
                         without_influence=loo[j],images_up=int((images>0).sum()),
                         images_down=int((images<0).sum()),images_tied=int((images==0).sum()),
                         states_up=int((diff>0).sum()),states_down=int((diff<0).sum()),
                         states_tied=int((diff==0).sum())))
    return rows

def timing(states,ts,ids):
    summary={}
    for net in ('gain','delta','actor','tca'):
        rows=[r for r in ts if r['net']==net]
        x=[r['median_ms'] for r in rows]
        summary[net]=dict(states=len(rows),median_ms=float(np.median(x)),p10_ms=float(np.quantile(x,.1)),
                          p90_ms=float(np.quantile(x,.9)),mean_ms=float(np.mean(x)))
    costs=[]
    for name in ids:
        slots={(r['net'],r['step']):r['median_ms'] for r in ts if r['name']==name}
        rs=[r for r in states if r['name']==name]
        assert len(rs)==16 and rs[0]['base']
        # A reuses its initial residual at base states, evaluates Delta at all other decisions.
        costs.append(dict(name=name,A_calls=1+sum(not r['base'] for r in rs),B_calls=16,
            A_ms=slots['gain',1]+sum(slots['delta',r['step']] for r in rs if not r['base']),
            B_ms=sum(slots['gain',r['step']] for r in rs)))
    roll={k:float(np.mean([v[k] for v in costs])) for k in ('A_ms','B_ms','A_calls','B_calls')}
    roll['diff_ms']=roll['B_ms']-roll['A_ms']
    summary['residual_16']=roll
    return summary,costs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path,help='Results directory containing the three historical runs and z-full-gain')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    assert __debug__
    torch.set_num_threads(2)
    meta=check(args.root)
    states,times,changes=replay(args.root,meta)
    ids=sorted({v['name'] for v in states})
    assert len(ids)==8
    counts=np.random.default_rng(SEED).multinomial(8,[.125]*8,10000)
    summary,images,pairs=[],[],[]
    for span,(a,b) in SPANS.items():
        rs=[r for r in states if a<=r['step']<=b]
        for g in GROUPS:
            s=aggregate(rs,g)
            summary.append(dict(span=span,arm=g,**s))
            for name in ids:
                images.append(dict(span=span,name=name,arm=g,**aggregate([r for r in rs if r['name']==name],g)))
        for g,ref in [('B','A'),('C','A'),('C','B')]:
            pairs.extend(compare(rs,g,ref,span,counts,ids))
    perf,costs=timing(states,times,ids)
    summary_json=dict(seed=SEED,draws=10000,metasha=digest(args.root/'z-full-gain/records/manifest.json'),
        images=ids,states=len(states),parents=sum(v['fresh'] for v in states),
        edited_positions=sum(v['edited'] for v in states),outside_positions=sum(v['outside'] for v in states),
        max_offset=max(v['max_offset'] for v in states),max_parent_gap=max(abs(v['parent_gap']) for v in states),
        max_feature_gap=max(v['x_gap'] for v in states),max_rule_gap=max(v['rule_gap'] for v in states),
        cpu_gpu_differences=sum(v[g+'_choice']!=v[g+'_cuda_choice'] for v in states for g in GROUPS),
        max_gpu_logit_diff=max(v[g+'_logit_gap'] for v in states for g in GROUPS),
        changed=len(changes),late_changed=sum(v['step']>8 for v in changes),
        timing=perf,summary=summary,paired_gain=[v for v in pairs if v['metric']=='gain'])
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('states',states),('images',images),('summary',summary),('contrasts',pairs),
                      ('changes',changes),('timing',times),('costs',costs)]:
        write(args.out/(name+'.csv'),data)
    (args.out/'summary.json').write_text(json.dumps(summary_json,sort_keys=True,indent=2,
        allow_nan=False)+'\n', encoding='utf8')
    for r in summary:
        print(r['span'],r['arm'],'MAE %.5f | sign %.5f | gain %.5f | harmful %d | undo %d | no-op %d'%(
            r['roi_mae'],r['accuracy'],r['gain'],r['harm'],r['bad_undo'],r['noop']))
    for r in summary_json['paired_gain']:
        if r['contrast']=='B-A':
            print(r['span'],'B - A %.4f [%.4f,%.4f]'%(r['mean'],r['lo'],r['hi']))

if __name__=='__main__':
    main()
