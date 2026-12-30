"""Independent CPU audit of candidate math, decisions, costs and per-image inference."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from collections import Counter
import numpy as np
import torch

def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def manual(x,w):
    # No model constructor or evaluation helper is used. All 144 actions are valid.
    def lin(key,v):
        return v @ w[key+'.weight'].T+w[key+'.bias']
    def silu(x):
        return x*torch.sigmoid(x)
    h=silu(lin('body.2',silu(lin('body.0',x))))
    pool=torch.cat([h.mean(1),h.max(1).values],-1)
    stop=lin('stop.2',silu(lin('stop.0',pool)))
    return torch.cat([stop,lin('move',h).squeeze(-1)],1)

def verify(a):
    root=a.root
    code=Path(__file__).resolve().parent
    folder=root/'z-full-gain'
    manifest=folder/'records/manifest.json'
    h=json.loads(manifest.read_text())
    assert sha(manifest)=='087297225d2796502fb2c2038a1af4e46bd9ec5dd65db79fdb70e74fc7c2c683'
    assert sha(code/'z_full_gain_collect.py')==h['code']
    assert sha(folder/'PROTOCOL.md')==h['protocol']
    assert sha(root/'z-hard/fit/student.pt')==h['student']
    for src,v in h['sources'].items():
        assert sha(code.parent/'src'/src)==v,src
    for src,v in [('gain/scaled.pt','predictor'),('delta/delta.pt','refiner')]:
        assert sha(root/'reduced-followup'/src)==h[v]
    w=load(root/'z-hard/fit/student.pt')
    states={(r['name'],int(r['step'])):r for r in read(a.eval/'states.csv')}
    old={(r['name'],int(r['step'])):r for r in read(root/'z-hard/eval/states.csv') if r['fold']=='hold'}
    assert len(old)==len(states)==128 and old.keys()==states.keys()
    cost={r['name']:r for r in read(a.eval/'costs.csv')}
    timing={(r['name'],int(r['step']),r['net']):r for r in read(a.eval/'timing.csv')}
    n=Counter()
    gaps={}
    def check(label,x,y,limit=1.e-8):
        worst=float(np.max(np.abs(np.asarray(x,dtype=float)-np.asarray(y,dtype=float))))
        assert worst<=limit,(label,worst)
        gaps[label]=max(worst,gaps.get(label,0.))
    vals={}
    for file in sorted(h['inputs']):
        src=root/'z-pilot/result/raw'/file
        record=folder/'records'/file
        assert sha(src)==h['inputs'][file] and sha(record)==h['outputs'][file]
        raw,got=load(src),load(record)
        name=raw['name']
        assert got['name']==name and raw['fold']=='hold'
        assert len(raw['rows'])==len(got['rows'])==16
        parent=objective=0.
        moves=Counter()
        weights=np.array([.8,.18,.02,0.])
        seen=set()
        val=[]
        ca=cb=0.
        for step,(ref,r) in enumerate(zip(raw['rows'],got['rows']),1):
            row=states[name,step]
            assert ref['valid'].all() and torch.equal(r['keys'],ref['keys'])
            assert ref['step']+1==r['t']==step and ref['last']==parent
            assert r['fresh']==(r['parent'] not in seen)
            seen.add(r['parent'])
            assert r['edited']==sum(k!=0 for k in moves.values())
            assert r['outside']==r['edited']
            n['out_of_range_edits']+=r['outside']
            if step==1:
                assert torch.equal(r['x'][0],r['x'][1])
                n['identical_initial']+=1
            assert abs(r['parent_obj']-objective)<.15
            pred=-(r['linear'].double().numpy()+r['diagonal'].double().numpy()) @ weights[:3]
            pred-=.002*r['full'].double().numpy()
            check('projected_distortion',pred,r['gain'],.002)
            check('baseline_proxy_rule',-(r['gain'][0]+r['rate_gain'][0]),ref['rule'],.002)
            check('baseline_features',r['x'][0],ref['x'],.001)
            logits=manual(r['x'],w)
            check('logits',logits,r['logits'],.0001)
            assert torch.equal(logits.argmax(1),r['logits'].argmax(1))
            assert len(r['times'])==3+(not r['base'])
            for k,seq in r['times'].items():
                check('timing_ms',np.median(seq),timing[name,step,k]['median_ms'])
                assert len(seq)==5 and min(seq)>0
                n['timed_calls']+=len(seq)
            cb+=np.median(r['times']['gain'])
            ca+=np.median(r['times']['gain' if step==1 else 'delta'])
            real=objective-ref['truth'][:,1].double().numpy()
            full=parent-ref['truth'][:,0].double().numpy()
            result=[]
            for i,k in enumerate('ABC'):
                choice=int(logits[i].argmax())
                assert int(row[k+'_choice'])==choice
                if i==0:
                    assert int(old[name,step]['hard_choice'])==choice
                g=full[choice-1] if choice else 0.
                check('gain',g,row[k+'_gain'])
                bad=g < -1.e-4
                assert int(row[k+'_harm'])==int(bad)
                idx,d=ref['keys'][choice-1].tolist() if choice else (-1,0)
                assert int(row[k+'_bad_undo'])==int(bad and moves[idx]*d<0)
                def sign(v):
                    return (v>1.e-4).astype(int)-(v < -1.e-4).astype(int)
                right=(sign(real)==sign(r['gain'][i].numpy())).sum()
                assert right==int(row[k+'_right'])
                area=got['area'].numpy()
                stats=r['errors'][i].numpy()
                for j,field in enumerate(('roi_mae','roi_mse','roi_bias')):
                    v=sum(float(stats[j,l])*weights[l] for l in range(3))/sum(area*weights)
                    check(field,v,row[k+'_'+field])
                check('full_mae',stats[0,3]/area[3],row[k+'_full_mae'])
                assert np.all(stats[1]+1.e-7>=stats[0]**2/area)
                n['decisions']+=1
                n['candidate_checks']+=len(real)
                result.append(g)
            val.append(result)
            if ref['choice']>=0:
                j=ref['choice']
                idx,d=ref['zkeys'][j].tolist()
                moves[idx]+=d
                parent,objective,_=ref['zval'][j].tolist()
        vals[name]=val
        check('cost_A',ca,cost[name]['A_ms'])
        check('cost_B',cb,cost[name]['B_ms'])
        n['unique_parents']+=len(seen)
        n['images']+=1


    assert n['images']==8 and n['decisions']==384 and n['unique_parents']==124
    assert n['candidate_checks']==55296 and n['identical_initial']==8
    scores=np.array([vals[k] for k in sorted(vals)])
    summary=read(a.eval/'summary.csv')
    pairs=read(a.eval/'contrasts.csv')
    counts=np.random.default_rng(122844).multinomial(8,[1/8]*8,10000)
    for span,ix in [('all',slice(16)),('first',slice(1)),('early',slice(4)),('mid',slice(4,8)),('late',slice(8,16))]:
        matrix=scores[:,ix,:]
        for i,k in enumerate('ABC'):
            block=next(r for r in summary if r['span']==span and r['arm']==k)
            check('mean',matrix[:,:,i].mean(),block['gain'])
            assert (matrix[:,:,i]<-1.e-4).sum()==int(block['harm'])
        diff=(matrix[:,:,1]-matrix[:,:,0]).mean(1)
        limits=np.percentile((counts*diff).sum(1)/8,[2.5,97.5])
        paired=next(r for r in pairs if r['span']==span and r['contrast']=='B-A' and r['metric']=='gain')
        check('bootstrap_ci',limits,[paired['lo'],paired['hi']])
        removed=[np.delete(diff,k).mean() for k in range(8)]
        check('leave_one_out',[min(removed),max(removed)],[paired['loo_min'],paired['loo_max']])
    return dict(status='PASS',counts=dict(n),max_abs_differences=gaps,
                evaluation={p.name:sha(p) for p in sorted(a.eval.glob('*')) if p.is_file()},
                source=sha(Path(__file__)))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--eval',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    assert __debug__
    torch.set_num_threads(2)
    out=verify(args)
    args.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(out['status'],out['counts'])

