"""First-action opportunity in archived measured, signed candidates at fixed states.

No sums across trajectory steps. This is a diagnostic using recorded ground
truth, not a policy, a byte-feasible bound or any new file generation.
"""
from report import ROOT,load,aligned,read,compare,vector,save_csv
import numpy as np
def run():
    path=ROOT/'block_archive/pipeline'
    dataset=read(ROOT.parent/'r4-block-grpo/pipeline/rows.json')
    assert len(dataset)==64
    bs,est=load('E00','hold')
    baseline,obs=load('O01','hold')
    aligned(bs,baseline,True)
    for k,j in [('L',bs),('ZZ',est),('OO',obs)]:
        aligned([q['methods'][k] for q in dataset],j,True)
    rows=[]
    for i,item in enumerate(dataset):
        arms=item['methods'];source=arms['L'];gt=source['sse'];region=source['roi_sse']
        truth={tuple(k[:2]):k[2:] for k in item['probes']}
        def one(k):
            si=[m for m in arms[k]['pool'] if m[2]]
            keys={tuple(m[:2]) for m in si}
            choice=tuple(arms[k]['actions'][0][0]) if arms[k]['actions'][0] else None
            assert keys<=truth.keys() and (choice is None or choice in keys)
            return keys,choice
        zx,za=one('ZZ');xo,oa=one('OO');zs,zo=one('ZO')
        assert zs==zx
        allset=zx|xo
        def gt_total(v):return gt-v[0]
        def gt_norm(v):return gt_total(v)/(gt+1.)
        def mixed(v):return .7*gt_norm(v)+.3*(region-v[1])/(region+1.)
        for name,fn in [('mixed',mixed),('gt_relative',gt_norm),('gt_sse',gt_total)]:
            val={k:fn(t) for k,t in truth.items()};val[None]=0.
            best=max(val[k] for k in zx|{None})
            union=max(val[k] for k in allset|{None})
            rows.append(dict(name=item['name'],metric=name,n_zero=len(zx),union=len(allset),
              actual=val[za],fix_score=val[zo],both=val[oa],best_zero=best,best_union=union,
              selection=best-val[za],coverage=union-best,total=union-val[za],
              first_same=za==oa,available=oa in zx,opportunity=union-best>1.e-9))
    out=[]
    for metric in ['mixed','gt_relative','gt_sse']:
        line=[r for r in rows if r['metric']==metric]
        f=['actual','fix_score','both','best_zero','best_union','selection','coverage','total']
        x=np.array([[r[k] for k in f] for r in line])
        rng=np.random.default_rng(1229)
        v=x[rng.integers(0,len(line),(10000,len(line)))].mean(1)
        a=x.mean(0)
        assert all(a[5:]>=0) and abs(a[5]+a[6]-a[7])<1.e-9
        t=dict(metric=metric,images=len(line),benefit_available=sum(r['opportunity'] for r in line))
        for k,z in enumerate(f):
            t[z]=a[k]
            t[z+'_lo'],t[z+'_hi']=np.quantile(v[:,k],[.025,.975])
        z=v[:,5]/v[:,7]
        t['fraction']=a[5]/a[7];t['fraction_lo'],t['fraction_hi']=np.quantile(z,[.025,.975])
        out.append(t)
        print(metric,'chosen {actual:.6f}, explicit {fix_score:.6f}, zero {best_zero:.6f}, union {best_union:.6f} in-pool {fraction:.4%} [{fraction_lo:.4%},{fraction_hi:.4%}], misses {benefit_available}'.format(**t))
    save_csv(path/'gap.csv',out);save_csv(path/'gap_images.csv',rows)
    effects=[]
    for x,y in [('ZO','ZZ'),('OO','OZ'),('OZ','ZZ'),('OO','ZO')]:
        a,b=([t['methods'][q] for t in dataset] for q in (x,y))
        effects.append(dict(arm=x,reference=y,**compare(b,a)))
    save_csv(path/'pairs_10k.csv',effects)
if __name__=='__main__':run()

