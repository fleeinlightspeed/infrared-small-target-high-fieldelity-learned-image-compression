"""One paired label-only comparison, with the exact archived fitting function."""
import argparse
import csv
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
import z_pilot_eval as pilot

SEED=122843
EPS=1.e-4
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def preflight(old,values):
    assert __debug__ and pilot.SEED==SEED and pilot.EPOCHS==40
    assert digest(Path(pilot.__file__))=='9f58d72dcbaee14d7d62bd3f32d5cd09cf16ea04957c3ad41c4f2aeca4f351cd'
    assert digest(old/'fit/student.pt')=='8413c95902da0370eafda85a9be024fcc6acdd49ff06c8a51c91ea42ae2e5a2c'
    assert digest(old/'fit/states.csv')=='1f306aa86e8686a1bf5c31a708f1f3852d44dc562a8c859070721bde3ee90224'
    assert digest(old/'fit/digests.json')=='85fdb7c3b5d8c83105f8b03c58e916310e876b20a9731c70d0526d43712f2c85'
    assert digest(old/'raw/plan.json')=='1a97ceba623fd0b451e816bd3f820849ae7b5fda4ae4844e37bd149034a01f07'
    doc=json.loads((old/'raw/plan.json').read_text())
    hashes=json.loads((old/'fit/digests.json').read_text())
    assert len(hashes)==24
    for name,h in hashes.items():
        assert digest(old/'raw'/name)==h
    vmeta=json.loads((values/'plan.json').read_text())
    assert vmeta['pilot_sha']==digest(old/'raw/plan.json')
    assert vmeta['script_sha']==digest(Path(__file__).with_name('z_align_collect.py'))
    assert len(set(n for f,n in doc['names']))==24


def label(r,truth):
    # Only the teacher scores change. Stay at this parent on insufficient gain.
    score=truth[:,0].masked_fill(~r['valid'],torch.inf)
    j=int(score.argmin())
    return j+1 if float(score[j])<r['last']-EPS else 0


def data_for(old,values,training):
    kept=[]
    refs=[]
    reuse,total=0,0
    for i in (range(16) if training else range(16,24)):
        item=load(old/'raw'/f'{i:02}.pt')
        assert item['fold']==('fit' if training else 'hold')
        if training:
            val=load(values/f'{i:02}.pt')
            assert val['name']==item['name'] and val['verified_replay']
            assert set(val['rows'])=={t for t,r in enumerate(item['rows']) if pilot.mapped(r)>=0}
        delta={}
        for t,r in enumerate(item['rows']):
            before=pilot.mapped(r)
            prev=r['choice']
            if not training or before>=0:
                truth=val['rows'][t] if training else r['truth']
                mask=r['valid']
                assert torch.isfinite(truth[mask]).all() and mask.sum()==144
                idx=label(r,truth)
                if training:
                    # Reuse the pilot's fit() unmodified. It remaps a signed key to a 1-based class.
                    changed=dict(x=r['x'],valid=mask,keys=r['keys'],zkeys=r['keys'],choice=idx-1)
                    assert pilot.mapped(changed)==idx
                    kept.append(changed)
                overlap=(r['keys'][:,None]==r['zkeys'][None]).all(-1)
                shared=mask & overlap.any(1)
                assert torch.equal(truth[shared],r['zval'][overlap[shared].long().argmax(1)])
                reuse+=int(shared.sum())
                total+=int(mask.sum())
                refs.append((item['name'],item['fold'],t,r,dict(delta),truth,before,idx))
            if prev>=0:
                k,d=r['zkeys'][prev].tolist()
                delta[k]=delta.get(k,0)+d
    if training:
        assert (len(kept),total,reuse,total-reuse)==(223,32112,4474,27638)
        assert sum(v[-2]==0 for v in refs)==18
    else:
        assert (len(refs),total,reuse)==(128,18432,2550)
    return kept,refs


def network(path):
    model=pilot.ResponseActor()
    model.load_state_dict(load(path))
    return model.eval()


@torch.no_grad()
def describe(refs,base,student,oldtab):
    out=[]
    for name,fold,t,r,delta,truth,before,idx in refs:
        prior=oldtab[name,t]
        assert int(prior['mapped'])==before
        mask=r['valid']
        values=np.r_[0.,r['last']-truth[:,0].double().numpy()]
        opt=max(values)
        assert abs(opt-values[idx])<=EPS
        act=np.flatnonzero(np.r_[True,mask.numpy()])
        def key(j):
            return tuple(r['keys'][j-1].tolist()) if j>0 else (-1,0)
        def undo(j):
            k,d=key(j)
            return int(delta.get(k,0)*d<0)
        a=r['choice']
        z_value=0. if a<0 else float(r['last']-r['zval'][a,0].item())
        if before>=0:
            assert abs(values[before]-z_value)<1.e-6
        row=dict(name=name,fold=fold,step=t+1,old_target=before,aligned_target=idx,
                 old_z_gain=z_value,oracle=opt,aligned_undo=undo(idx),
                 relabelled=int(before>=0 and before!=idx),
                 target_id=key(idx)[0],target_sign=key(idx)[1],
                 proxy_gain=float(values[int(prior['proxy_choice'])]))
        for tag,net in [('old',base),('new',student)]:
            scores=net(r['x'][None],mask[None])[0].double().numpy()
            order=act[np.argsort(-scores[act],kind='stable')]
            j=int(order[0])
            if tag=='old':
                assert j==int(prior['student_choice'])
                if fold=='hold':
                    assert abs(values[j]-float(prior['student_gain']))<1e-6
            chosen=values[j]
            ranks=scores[act[1:]]
            delta_j=values[act[1:]]
            u,v=np.triu_indices(len(ranks),1)
            d=delta_j[u]-delta_j[v]
            use=np.abs(d)>EPS
            prod=(d*(ranks[u]-ranks[v]))[use]
            info=dict(choice=j,coord=key(j)[0],sign=key(j)[1],undo=undo(j),noop=int(j==0),
                      bad_undo=int(undo(j) and chosen< -EPS),gain=float(chosen),harm=int(chosen< -EPS),
                      positive=int(chosen>EPS),regret=opt-chosen,hit=int(j==idx),
                      hit5=int(idx in order[:5]),opt=int(chosen>=opt-1.e-6),
                      opt5=int(max(values[order[:5]])>=opt-1.e-6),
                      rho=pilot.spearman(ranks,delta_j),
                      pair=float(np.mean(.5+.5*np.sign(prod))) if len(prod) else None,
                      old_hit=int(j==before))
            row.update({tag+'_'+k:v for k,v in info.items()})
        row['delta']=row['new_gain']-row['old_gain']
        out.append(row)
    return out


def aggregate(rows):
    s=dict(n=len(rows),original_noop_label=sum(r['old_target']==0 for r in rows),
           aligned_noop_label=sum(r['aligned_target']==0 for r in rows),
           edit_to_noop=sum(r['old_target']>0 and r['aligned_target']==0 for r in rows),
           noop_to_edit=sum(r['old_target']==0 and r['aligned_target']>0 for r in rows),
           changed_choice=sum(r['old_choice']!=r['new_choice'] for r in rows),
           new_better=sum(r['delta']>EPS for r in rows),new_worse=sum(r['delta']< -EPS for r in rows))
    for k in ('aligned_undo','relabelled'):
        s[k]=sum(r[k] for r in rows)
    for k in ('oracle','proxy_gain','old_z_gain','delta'):
        s[k]=float(np.mean([r[k] for r in rows]))
    for tag in ('old_','new_'):
        for suffix in ('gain','regret','pair','rho'):
            k=tag+suffix
            vals=[r[k] for r in rows if r[k] is not None]
            s[k]=float(np.mean(vals)) if vals else None
        for suffix in ('harm','positive','noop','hit','hit5','opt','opt5','undo','bad_undo','old_hit'):
            k=tag+suffix
            s[k]=sum(r[k] for r in rows)
    return s


def summary(rows):
    hold=[r for r in rows if r['fold']=='hold']
    fit=[r for r in rows if r['fold']=='fit']
    by_image=[dict(name=n,**aggregate([r for r in hold if r['name']==n])) for n in dict.fromkeys(r['name'] for r in hold)]
    assert len(by_image)==8 and all(r['n']==16 for r in by_image)
    result={'fit':aggregate(fit),'hold':aggregate(hold)}
    for lo,hi in [(1,1),(1,4),(5,8),(9,16),(5,16)]:
        result[f'hold_{lo}-{hi}']=aggregate([r for r in hold if lo<=r['step']<=hi])
    rng=np.random.default_rng(SEED)
    draw=rng.integers(8,size=(5000,8))
    intervals={}
    for metric in ('delta','new_gain','old_gain','new_minus_proxy','rho','pair','gain','harm','undo','opt','opt5'):
        def extract(d):
            if metric=='new_minus_proxy':
                return d['new_gain']-d['proxy_gain']
            if metric in d:
                return d[metric]
            result=d['new_'+metric]-d['old_'+metric]
            return result/16 if metric in ('harm','undo','opt','opt5') else result
        a=np.array([extract(d) for d in by_image])
        loo=(a.sum()-a)/7
        intervals[metric]=dict(mean=float(a.mean()),positive=int((a>0).sum()),
            ci95=np.quantile(a[draw].mean(axis=1),[.025,.975]).tolist(),
            remove_one_range=[float(loo.min()),float(loo.max())])
    result['image_bootstrap']=intervals
    return result,by_image


def main():
    p=argparse.ArgumentParser()
    p.add_argument('old',type=Path)
    p.add_argument('values',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--replay',type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    preflight(a.old,a.values)
    kept,fitrefs=data_for(a.old,a.values,True)
    assert len(kept)==223
    a.out.mkdir(parents=True,exist_ok=False)
    if a.replay:
        student=network(a.replay/'student.pt')
        log=json.loads((a.replay/'fit.json').read_text())
    else:
        torch.manual_seed(SEED)
        student,log=pilot.fit(kept)
        torch.save(student.state_dict(),a.out/'student.pt')
    (a.out/'fit.json').write_text(json.dumps(log,indent=2)+'\n')
    base=network(a.old/'fit/student.pt')
    with (a.old/'fit/states.csv').open(encoding='utf-8-sig') as f:
        oldtab={(r['name'],int(r['step'])):r for r in csv.DictReader(f)}
    _,holdrefs=data_for(a.old,a.values,False)
    rows=describe(fitrefs+holdrefs,base,student,oldtab)
    doc,images=summary(rows)
    assert doc['hold']['old_harm']==75 and doc['hold']['old_undo']==33
    assert doc['hold']['old_opt']==9 and doc['hold']['old_opt5']==25
    assert abs(doc['hold']['old_gain']-.2533978968858719)<1.e-7
    pilot.write_table(a.out/'states.csv',rows)
    pilot.write_table(a.out/'hold.csv',images)
    (a.out/'values_sha.json').write_text(json.dumps({f.name:digest(f) for f in sorted(a.values.glob('*.pt'))},indent=2)+'\n')
    (a.out/'summary.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:doc[k] for k in ('fit','hold','image_bootstrap')},indent=2))


if __name__=='__main__':
    main()
