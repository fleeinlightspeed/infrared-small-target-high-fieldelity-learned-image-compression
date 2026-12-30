"""Descriptive target-size diagnostics. Keep every component from one image in the same bootstrap draw."""
import numpy as np
from routes import GROUPS
from confirm_effects import testid
from report import ROOT,save_csv,read,load,aligned,ratio
def main():
    split='test'
    l,r=load('E01',split)
    groups={'original':['E00'],'no_delta':['E03'],'rule_delta':['E02'],'r4_24':['I04'],**GROUPS}
    groups.update(distill=['D03'],copy=['U04'],linear14=['D05'],log7=['D08'],log14=['D06'])
    def flat(v,k):return np.array([o[k] for row in v for o in row['objects']])
    sz=flat(l,'area');at=np.repeat(np.arange(len(l)),[len(h['objects']) for h in l])
    n=len(l)
    assert len(at)==len(sz)==945 and n==664
    for src in ['P01','G01','G02','G03','G04','G05','G06','H01','H02','I02','W01','W04','W06','W07']:
        if (ROOT/'runs'/testid(src)/'test'/'verified.json').exists():groups[src]=[src]
    scores={}
    for tag,arms in groups.items():
        values=[]
        for a in arms:
            b,z=load(testid(a),split);aligned(b,l,True)
            for x,y in zip(l,z):
                assert [(u['area'],u['id'],u['missed']) for u in x['objects']]==[(v['area'],v['id'],v['missed']) for v in y['objects']]
            values.append(flat(z,'sse'))
        scores[tag]=np.stack(values)
    rng=np.random.default_rng(1229);out=[]
    draws=rng.integers(0,n,(10000,n),dtype=np.int32)
    cnt=np.stack([np.bincount(x,minlength=n) for x in draws]).astype(np.float64)
    for cat,valid in [('small_le16',sz<=16),('larger_gt16',sz>16),('all',sz>0)]:
        def total(x):return np.bincount(at[valid],weights=x[valid],minlength=n)
        a=flat(l,'sse');h=total(a);u=total(flat(r,'sse'))
        for name,ss in scores.items():
            g=np.stack([total(v) for v in ss])
            ch=cnt@h;cu=cnt@u;cg=cnt@g.T
            assert (cg>0).all()
            d=ratio(u.sum(),g.sum(1)).mean()
            low,high=np.quantile(ratio(cu[:,None],cg).mean(1),[.025,.975])
            gl,gh=np.quantile(ratio(ch[:,None],cg).mean(1),[.025,.975])
            row=dict(route=name,arms=' '.join(map(testid,groups[name])),seeds=len(ss),area=cat,count=int(valid.sum()),
                     images=len(set(at[valid])),gain=ratio(h.sum(),g.sum(1)).mean(),lo=gl,hi=gh,delta=d,lo_delta=low,hi_delta=high,
                     loss=(ss[:,valid]>a[valid]).sum(1).mean(),win=(ss[:,valid]<a[valid]).sum(1).mean(),
                     down1=((ss[:,valid]>a[valid])&(ss[:,valid]>=a[valid]*10**.1)).sum(1).mean())
            if cat=='all':
                assert abs(row['gain']-np.mean([read(ROOT/'runs'/testid(x)/split/'verified.json')['metrics']['gain'] for x in groups[name]]))<1.e-7
            out.append(row)
            if cat=='small_le16':print('{route} {gain:+.3f} {delta:+.3f} [{lo_delta:+.3f},{hi_delta:+.3f}] losses {loss:.1f}/{count}'.format(**row))
    save_csv(ROOT/'risk/target_size_routes.csv',out)
if __name__=='__main__':main()
