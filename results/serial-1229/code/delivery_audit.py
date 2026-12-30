"""Post-delivery diagnostics. No thresholds, scoring changes, retraining or per-frame route selection."""
from report import ROOT, read, load, aligned, vector, save_csv, ratio
import sys, numpy as np

def masks(l,z):
    for a,b in zip(l,z):
        assert [(o['id'],o['area'],o['missed']) for o in a['objects']]==[(o['id'],o['area'],o['missed']) for o in b['objects']]
        assert abs(sum(o['sse'] for o in b['objects'])-b['sse'])<1e-6
        roi=.80*b['core_fp32']+.18*b['halo_fp32']+.02*b['box_fp32']
        assert np.isclose(roi,b['roi_sse'],rtol=3e-6,atol=1e-6)
        assert b['size']<=a['size'] and b['reconstructions']==0
        if b['reason']!='accepted': assert a['sha']==b['sha']
    return np.array([v['reason']=='accepted' for v in z])

def members(arm,split,l,z):
    take=masks(l,z)
    idx=np.flatnonzero(take)
    pred=-vector([z[i] for i in idx],'predicted_delta')
    real=(vector(l,'roi_sse')-vector(z,'roi_sse'))[idx]
    gt=(vector(l)-vector(z))[idx]
    assert np.all(pred>0)
    # Error on the actual accepted path only. The mask-based score is distinct from GT SSE.
    risk=dict(arm=arm,split=split,n=len(z),n_accept=len(idx),
        pred_mean=pred.mean(),measured_mean=real.mean(),gt_mean=gt.mean(),mae=np.mean(abs(real-pred)),
        rms=np.sqrt(np.mean((real-pred)**2)),estimation_corr=np.corrcoef(real,pred)[0,1],
        gt_roi_corr=np.corrcoef(real,gt)[0,1],worse_roi=int((real<0).sum()),worse_gt=int((gt<0).sum()),
        worse_both=int(((real<0)&(gt<0)).sum()),worse_gt_only=int(((real>=0)&(gt<0)).sum()),
        worse_roi_only=int(((real<0)&(gt>=0)).sum()))
    index=np.repeat(np.arange(len(l)),[len(i['objects']) for i in l])
    def flat(v,key):return np.array([o[key] for frame in v for o in frame['objects']])
    a,b,area,miss=flat(l,'sse'),flat(z,'sse'),flat(l,'area'),flat(l,'missed').astype(bool)
    worse=np.bincount(index[b>a],minlength=len(l))
    wins=np.bincount(index[b<a],minlength=len(l))
    risk.update(mixed_frames=int(((wins>0)&(worse>0)).sum()),
                any_worse_frames=int((worse>0).sum()),
                any_1db_loss_frames=len(set(index[(b>=a*10**.1)&(b>a)])))
    assert np.isclose(a.sum(),vector(l).sum()) and np.isclose(b.sum(),vector(z).sum())
    subsets=[]
    for label,sel in [('all',area>0),('small',area<=16),('large',area>16),('miss',miss),('hit',~miss)]:
        x,y=a[sel],b[sel]
        if not len(x):continue
        subsets.append(dict(arm=arm,split=split,group=label,objects=len(x),frames=len(set(index[sel])),
            gain=ratio(x.sum(),y.sum()),weighted_per_object=ratio((x/area[sel]).sum(),(y/area[sel]).sum()),
            win=(x>y).sum(),tie=(x==y).sum(),loss=(x<y).sum(),down1=((y>x)&(y>=x*10**.1)).sum(),
            total_saved=x.sum()-y.sum()))
    return take,risk,subsets

def parts(k,ref,split,l,r,z,yes,alt):
    # These states result from the two policies. The decomposition cannot identify a causal effect of fallback.
    out=[];err=vector(r)-vector(z);base=vector(l)
    hard=np.zeros(len(l),bool);hard[base.argsort(kind='stable')[3*len(l)//4:]]=True
    saved=base-vector(r)
    def part(label,t):
        return dict(arm=k,split=split,ref=ref,part=label,n=int(t.sum()),wins=int((err[t]>0).sum()),
            ties=int((err[t]==0).sum()),losses=int((err[t]<0).sum()),
            target_sse_saved_vs_ref=float(err[t].sum()),sse_pct_of_ref_savings=100*err[t].sum()/saved.sum(),
            target_sse_saved_vs_L=(base-vector(z))[t].sum(),ref_saved_vs_L=saved[t].sum(),
            diff_bytes=int((vector(z,'size')-vector(r,'size'))[t].sum()))
    out.append(part('total',hard|~hard))
    for name,v in [('both',yes&alt),('ref_only',yes&~alt),('alternative_only',~yes&alt),('none',~yes&~alt),
                   ('highest_L_SSE_25pct',hard),('other_75pct',~hard)]:
        out.append(part(name,v))
    assert np.isclose(sum(v['target_sse_saved_vs_ref'] for v in out[1:5]),err.sum())
    assert np.isclose(sum(v['target_sse_saved_vs_ref'] for v in out[5:]),err.sum())
    return out

def tails(k,ref,split,l,r,z):
    def arr(v):
        u=vector(v);x=vector(l)
        a=np.array([o['sse'] for q in l for o in q['objects']])
        b=np.array([o['sse'] for q in v for o in q['objects']])
        idx=np.repeat(np.arange(len(l)),[len(i['objects']) for i in l])
        return {'image_loss':(u>x).astype(int),'image_down_1':((u>x)&(u>=x*10**.1)).astype(int),
            'any_object_loss':np.minimum(1,np.bincount(idx[b>a],minlength=len(l))),
            'any_object_down_1':np.minimum(1,np.bincount(idx[(b>a)&(b>=a*10**.1)],minlength=len(l)))}
    first=arr(r);second=arr(z)
    out=[]
    for name,x in first.items():
        y=second[name]
        # Multinomial on {-1,0,1} exactly resamples the paired empirical distribution.
        n=len(x);freq=np.bincount(y-x+1,minlength=3)
        draw=np.random.default_rng(1229).multinomial(n,freq/n,10000)
        lo,hi=np.quantile(100*(draw[:,2]-draw[:,0])/n,[.025,.975])
        out.append(dict(arm=k,split=split,ref=ref,measure=name,ref_events=x.sum(),events=y.sum(),
            both=((x>0)&(y>0)).sum(),new_loss=freq[2],no_longer_loss=freq[0],
            delta_pp=100*(y-x).mean(),lo_pp=lo,hi_pp=hi))
    return out

def run(strict=False):
    records=[read(p) for p in sorted((ROOT/'assets').glob('*-frozen.json'))]
    assert len(records)==38
    risks=[];objects=[];effects=[];changes=[]
    for split,ref in [('hold','E00'),('test','E01')]:
        l,r=load(ref,split)
        yes=masks(l,r)
        for k in [ref]+[x['arm' if split=='test' else 'source'] for x in records]:
            if not (ROOT/'runs'/k/split/'verified.json').exists():
                assert not strict, k
                continue
            b,z=load(k,split);aligned(l,b,True)
            alt,risk,subset=members(k,split,l,z)
            risks.append(risk);objects.extend(subset)
            if k!=ref:
                effects.extend(parts(k,ref,split,l,r,z,yes,alt))
                changes.extend(tails(k,ref,split,l,r,z))
    if strict:assert len(risks)==78 and len(effects)==76*7
    save_csv(ROOT/'risk/tail_events.csv',changes)
    save_csv(ROOT/'risk/accepted_paths.csv',risks)
    save_csv(ROOT/'risk/object_conditions.csv',objects)
    save_csv(ROOT/'risk/effect_by_acceptance.csv',effects)
    print('matched conditions',len(risks),'object subsets',len(objects),'effect parts',len(effects))
    for row in risks:
        if row['arm'] in sys.argv[1:]:
            print('{arm} {n_accept} accepted predicted {pred_mean:.2f} trueROI {measured_mean:.2f} MAE {mae:.2f} loss ROI {worse_roi} GT {worse_gt} both {worse_both} GT-only {worse_gt_only} mixed {mixed_frames} down1 {any_1db_loss_frames}'.format(**row))
if __name__=='__main__':run('--strict' in sys.argv)
