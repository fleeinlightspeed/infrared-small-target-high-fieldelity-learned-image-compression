"""Independently replay the frozen measurements on CPU using the original Z trajectory."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

EPS=1.e-4


def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def signs(x):
    return np.sign(np.where(abs(x)<=EPS,0.,x))


def classify(x,weights):
    # Read weights directly, independently of ResponseActor and its feature code.
    def linear(layer,v):
        return F.linear(v,weights[layer+'.weight'],weights[layer+'.bias'])
    h=F.silu(linear('body.0',x))
    h=F.silu(linear('body.2',h))
    global_features=torch.cat([h.mean(dim=1),h.amax(dim=1)],dim=1)
    stop=linear('stop.2',F.silu(linear('stop.0',global_features)))
    logits=torch.cat([stop,linear('move',h).squeeze(-1)],dim=1)
    return logits.argmax(dim=1).tolist()


def numeric(a,b,limit,stat,field):
    diff=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    assert diff<=limit,(field,diff,limit)
    stat[field]=max(stat.get(field,0.),diff)


def source_checks(root):
    job=root/'z-residual'
    plan=json.loads((job/'observations/plan.json').read_text())
    assert sha(job/'observations/plan.json')=='82c69eca42c44ad0652769ae5774d36e1eabe7b93b5c7a89d60fadf0f069fa04'
    assert sha(job/'PROTOCOL.md')==plan['protocol']
    code=Path(__file__).resolve().parent
    assert sha(code/'z_residual_collect.py')==plan['source']==(job/'checked.sha').read_text().strip()
    for name,h in plan['source_dependencies'].items():
        assert sha(code.parent/'src'/name)==h,name
    for key in ('check','collect'):
        assert (job/(key+'.status')).read_text().strip()=='0'
        assert (job/(key+'.log')).read_text().splitlines()[-1].startswith('PASS')
    assert sha(root/'z-hard/fit/student.pt')=='1b46659e87c1febf8894bcbbac2239dcb9365fd8de90a6459b1581c1dba11f41'
    return plan


def previous_modules(root,images):
    """Verify the actual R4 module checkpoint and provenance, including dev overlap."""
    ops=Path(__file__).resolve().parent
    archive=root/'reduced-followup'
    plan=json.loads((root/'z-pilot/result/raw/plan.json').read_text())
    suite=ops/'roi664_reduced.json'
    assert sha(suite)=='30a96c3173a26754ab71fdf6e06c89a0aff6f06cc24703d39c50216376c53d8e'
    jobs={x['name']:x for x in json.loads(suite.read_text())}
    r4=jobs['R4_roi_zero_scaled']
    assert r4['refiner_sha256']==jobs['R4_roi_one_joint']['refiner_sha256']
    evidence={}
    for name,checkpoint,job,tag in [('gain','scaled.pt','predictor','sha256'),
                                    ('delta','delta.pt','refiner','refiner_sha256')]:
        source=ops/('fit_reduced_'+name+'.py')
        log=json.loads((archive/name/'fit.json').read_text())
        path=archive/name/checkpoint
        assert sha(source)==log['code']
        assert sha(path)==plan[job]==r4[tag]
        assert set(images)<=set(log['dev']) and not set(images)&set(log['train'])
        data=load(path)
        assert data['kind']==name
        evidence[name]=dict(sha256=sha(path),source=sha(source),train=len(log['train']),
                            dev=len(log['dev']),dev_overlap=len(set(log['dev'])&set(images)))
        if name=='gain':
            calibration=json.loads((archive/name/'calibration.json').read_text())
            assert data['factor']==calibration['factor']
            evidence[name].update(calibration)
    return evidence


def features(r,stat):
    # Region 0..2 = core, dilated and box. All rows, including whole-image
    # distortion, use the original stored variance/energy convention.
    x=r['x'].numpy().astype(float)
    assert x.shape==(3,144,28) and np.isfinite(x).all()
    w=np.array([.8,.18,.02])
    unchanged=[*range(10),11,19,21,22,23,24,27]
    for i in (1,2):
        np.testing.assert_array_equal(x[0,:,unchanged],x[i,:,unchanged])
    np.testing.assert_array_equal(x[0,:,10],x[1,:,10])
    lin=r['linear'].double().numpy()
    diag=r['diagonal'].double().numpy()
    noise=r['noise'].double().numpy()
    np.testing.assert_array_equal(diag[0],diag[1])
    assert (noise>=0).all() and (diag>=noise[None]-1.e-5).all()
    full=r['full'].double().numpy()
    inc=lin+diag
    weighted=inc@w
    est=-weighted-.002*full
    stored=r['gain'].double().numpy()
    numeric(est,stored,.001,stat,'projected_gain')
    numeric(stored[1]-stored[0],(lin[0]-lin[1])@w,.001,stat,'only_linear_change_AB')
    start=r['initial'].double().numpy()
    np.testing.assert_array_equal(start[1],start[2])
    assert (start>=0).all()
    # Features use a float32 addition before the log. Reproduce the exact
    # float32 argument, then verify using NumPy's independent float64 log.
    step=lin.astype('f')+diag.astype('f')
    all_step=np.concatenate([step,np.broadcast_to(full.astype('f')[None,:,None],(3,144,1))],axis=-1)
    base=start.astype('f')[:,None,:]
    a=np.maximum(base+1,1.e-5).astype(float)
    b=np.maximum(base+all_step+1,1.e-5).astype(float)
    psnr=(np.log10(a)-np.log10(b))*np.array([10,10,40,1000])
    numeric(x[:,:,12:16],psnr.clip(-8,8),.0011,stat,'psnr')
    numeric(x[:,:,16:20],np.arcsinh(all_step/[5,10,20,100]).clip(-8,8),2.e-6,stat,'deltas')
    numeric(x[:,:,20],np.arcsinh(weighted/5).clip(-8,8),.0001,stat,'roi')
    numeric(x[:,:,10],np.log1p(diag[:,:,0]/10).clip(-8,8),2.e-6,stat,'curvature')
    numeric(x[:,:,25:27],np.log1p(start[:,None,[0,3]]/[25,65536]).clip(-8,8),2.e-6,stat,'parent_energy')
    return stored


def audit(root,folder):
    plan=source_checks(root)
    summary=json.loads((folder/'summary.json').read_text())
    assert summary['code_sha256']==sha(Path(__file__).with_name('z_residual_eval.py'))
    weights=load(root/'z-hard/fit/student.pt')
    states=read(folder/'states.csv')
    edits=read(folder/'fixed.csv')
    values=read(folder/'candidates.csv')
    hard={(s['name'],int(s['step'])):s for s in read(root/'z-hard/eval/states.csv') if s['fold']=='hold'}
    direct={(s['name'],int(s['step'])+1):s for s in read(root/'z-pilot/result/fit/states.csv') if s['fold']=='hold'}
    assert len(states)==128 and len(values)==18432 and len(edits)==127
    stat={}
    issues=Counter()
    seen_images,ids,nf=[],0,0
    all_est,all_d,all_returns=[],[],[]
    old_signs=[]
    for fi in range(16,24):
        file=str(fi)+'.pt'
        path=root/'z-pilot/result/raw'/file
        measured=root/'z-residual/observations'/file
        assert sha(path)==plan['pilot_inputs'][file] and sha(measured)==plan['measurements'][file]
        raw,obs=load(path),load(measured)
        name=raw['name']
        assert obs['name']==name and name not in seen_images and raw['fold']=='hold'
        seen_images.append(name)
        history=Counter()
        previous=(0.,0.)
        hashes={}
        for t,ref in enumerate(raw['rows'],1):
            i=len(all_d)
            rec=obs['rows'][t-1]
            state=states[i]
            k=name,t
            assert state['name']==name and int(state['step'])==t==rec['step']
            assert ref['last']==previous[0] and rec['parent_obj']==previous[1]
            key=tuple(sorted((a,b) for a,b in history.items() if b))
            assert rec['fresh']==(key not in hashes)
            hashes.setdefault(key,rec['parent'])
            assert hashes[key]==rec['parent']==state['parent']
            assert torch.equal(rec['keys'],ref['keys']) and bool(ref['valid'].all())
            assert torch.equal(rec['x'][0,:,1]>1.,torch.tensor([history[a]*b<0 for a,b in rec['keys'].tolist()]))
            tab=ref['truth'].double().numpy()
            price=lambda d:.075*d+.30*np.maximum(0,d+2)+1.8*np.maximum(0,d-8)
            numeric(tab[:,0],tab[:,1]+price(tab[:,2]),.001,stat,'true_price_identity')
            d=previous[1]-tab[:,1]
            total=previous[0]-tab[:,0]
            g=features(rec,stat)
            numeric(rec['replay_obj'],previous[1],.15,stat,'parent_replay')
            numeric(rec['x'][0].numpy(),ref['x'].numpy(),.001,stat,'original_features')
            price_gain=rec['price_gain'].double().numpy()
            numeric(g[0]+price_gain,-ref['rule'].numpy(),.002,stat,'original_rule')
            x=rec['x'][0].double().numpy()
            assert np.max(np.abs(x[:,[9,23]]))<8
            spent=5*np.sinh(x[:,23])
            dr=np.sinh(x[:,9])
            numeric(price_gain,(price(spent) if key else 0.)-price(spent+dr),.001,stat,'estimated_price')
            all_est.append(g)
            all_d.append(d)
            # Counts only. Do not replace D with a different reference.
            near=np.abs(d)<=abs(rec['replay_obj']-previous[1])+EPS
            issues['d_within_replay_gap']+=int(near.sum())
            issues['late_d_within_replay_gap']+=int(near.sum()) if t>=9 else 0
            bank=values[i*144:(i+1)*144]
            assert [(v['name'],int(v['step']),int(v['choice']),int(v['coord']),int(v['sign'])) for v in bank]==[
                (name,t,j+1,*a) for j,a in enumerate(ref['keys'].tolist())]
            for field,actual in zip(('A','B','C','D','price_gain','total_gain'),[*g,d,price_gain,total]):
                np.testing.assert_array_equal(np.array([float(v[field]) for v in bank]),actual)
            net=classify(rec['x'],weights)
            assert net[0]==int(hard[k]['hard_choice'])
            projected=[int(np.argmax(np.insert(a+price_gain,0,0.))) for a in g]
            assert projected[0]==int(direct[k]['proxy_choice'])
            gains=[]
            for label,choices in [('direct',projected),('actor',net)]:
                for tag,c in zip('ABC',choices):
                    p=label+'_'+tag+'_'
                    gain=total[c-1] if c else 0.
                    pos,dr0=ref['keys'][c-1].tolist() if c else (-1,0)
                    assert c==int(state[p+'choice']) and gain==float(state[p+'gain'])
                    assert int(state[p+'bad_undo'])==int(history[pos]*dr0<0 and gain < -EPS)
                    assert int(state[p+'harm'])==int(gain < -EPS) and int(state[p+'noop'])==int(not c)
                    gains.append(float(gain))
            all_returns.append(gains)
            if net[0]:
                v=edits[nf]
                nf+=1
                index=net[0]-1
                assert (v['name'],int(v['step']),int(v['choice']))==(name,t,net[0])
                assert float(v['D'])==d[index] and float(v['total_gain'])==total[index]
                assert int(v['prior_wrong'])==int(g[0,index]>EPS and d[index] < -EPS and total[index] < -EPS)
                old_signs.append([*(signs(g[:,index])==signs(d[index])),int(v['prior_wrong']),
                                  int(state['actor_A_bad_undo']),int(name=='000593.png' and int(v['coord'])==52057)])
            if ref['choice']>=0:
                a=ref['choice']
                assert a==int(ref['zval'][:,0].argmin())
                pos,dr0=ref['zkeys'][a].tolist()
                history[pos]+=dr0
                previous=tuple(ref['zval'][a,:2].tolist())
        assert len(hashes)==len(set(hashes.values()))==obs['distinct']
        ids+=len(hashes)
    assert ids==124 and nf==127

    old=np.asarray(old_signs,dtype=int)
    for name,sel in [('all',np.ones(127,bool)),('prior_wrong',old[:,3]>0),('others',old[:,3]==0),
                     ('bad_undo',old[:,4]>0),('special',old[:,5]>0)]:
        fixed=summary['fixed'][name]
        assert fixed['n']==int(sel.sum())
        for i,g in enumerate('ABC'):
            assert fixed[g+'_correct']==int(old[sel,i].sum())
            assert fixed[g+'_new_errors']==int((sel & (old[:,0]==1) & (old[:,i]==0)).sum())
            assert fixed[g+'_fixed']==int((sel & (old[:,0]==0) & (old[:,i]==1)).sum())
    assert summary['images']==seen_images
    gs=np.stack(all_est).reshape(8,16,3,144)
    truth=np.stack(all_d).reshape(8,16,1,144)
    returns=np.asarray(all_returns).reshape(8,16,2,3)
    rep=np.random.default_rng(122843).choice(8,(5000,8),replace=True)
    first={}
    for stage,span in [('early',slice(4)),('middle',slice(4,8)),('late',slice(8,16)),
                       ('all',slice(None)),('first',slice(1))]:
        valid=gs[:,span]
        d=truth[:,span]
        metrics={'mae':np.abs(valid-d).mean(axis=(1,3)),
            'accuracy':(signs(valid)==signs(d)).mean(axis=(1,3)),
            'direct_gain':returns[:,span,0].mean(axis=1),'actor_gain':returns[:,span,1].mean(axis=1)}
        for measure,x in metrics.items():
            for i,g in enumerate('ABC'):
                col=g+'_'+measure if '_' not in measure else measure.split('_')[0]+'_'+g+'_gain'
                if stage=='first':
                    first[col]=float(x[:,i].mean())
                else:
                    numeric(summary['stages'][stage][col],x[:,i].mean(),1.e-10,stat,'averages')
            if stage=='first':
                continue
            for target,source in ((1,0),(2,1),(2,0)):
                dx=x[:,target]-x[:,source]
                band=np.quantile(dx[rep].mean(axis=1),[.025,.975])
                label='ABC'[target]+'-'+'ABC'[source]+'_'+measure
                record=summary['paired'][stage][label]
                numeric([record['lo'],record['hi']],band,1.e-10,stat,'intervals')
    return dict(status='PASS',distinct=ids,states=len(states),candidates=len(values),fixed=nf,
        replayed_choices=6*len(states),historical_choices=2*len(states),max_deviation=stat,
        near_threshold=dict(issues),first_step_descriptive=first,
        previous_modules=previous_modules(root,seen_images))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--eval',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    assert __debug__
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    job=args.results/'z-residual'
    report=audit(args.results,args.eval or job/'eval')
    body=json.dumps(report,indent=2,allow_nan=False)+'\n'
    (args.out or job/'audit.json').write_text(body)
    print(body)


if __name__=='__main__':
    main()
