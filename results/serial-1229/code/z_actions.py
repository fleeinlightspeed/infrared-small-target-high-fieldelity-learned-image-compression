"""Action-aligned audit in addition to (not in place of) strict tensor comparison."""
from report import ROOT,read,save_csv
from upstream_check import digest
import sys,torch
def get(p):return torch.load(p,weights_only=True,map_location='cpu')
def keys(row):return list(map(tuple,row['keys'].tolist()))
def run(mode):
    raw=mode=='raw'
    old=ROOT.parent/'z-pilot/result/raw'
    new=ROOT/'runs/ZC1/raw'
    if not raw:
        va=ROOT.parent/'z-align/values'
        vb=ROOT/'runs/ZC2/values'
        assert read(va/'plan.json')==read(vb/'plan.json')
    table=[]
    for i in range(24 if raw else 16):
        f=f'{i:02d}.pt'
        a,b=get(old/f),get(new/f)
        assert digest(new/f)==read(new.parent/'fit/digests.json')[f]
        assert a.keys()==b.keys()
        for k in a.keys()-{'seconds','rows'}:assert a[k]==b[k],k
        assert len(a['rows'])==len(b['rows'])==16
        if not raw:
            ua,ub=get(va/f),get(vb/f)
            assert ua.keys()==ub.keys() and ua['rows'].keys()==ub['rows'].keys()
            for k in ua.keys()-{'seconds','rows'}:assert ua[k]==ub[k],k
        for t,(x,y) in enumerate(zip(a['rows'],b['rows'])):
            assert x.keys()==y.keys()
            for k in x.keys()-{'x','rule','keys','valid','truth'}:
                if torch.is_tensor(x[k]):assert torch.equal(x[k],y[k]),k
                else:assert x[k]==y[k],k
            p,q=keys(x),keys(y)
            assert len(set(p))==len(set(q))==144 and set(p)==set(q)
            ix=[q.index(key) for key in p]
            assert torch.equal(x['valid'],y['valid'][ix])
            if not raw and t not in ua['rows']:continue
            r=dict(name=a['name'],fold=a['fold'],step=t+1,order_changes=sum(j!=h for j,h in enumerate(ix)),
                   max_abs_x=float((x['x']-y['x'][ix]).abs().max()),max_abs_rule=float((x['rule']-y['rule'][ix]).abs().max()),
                   rule_action_same=int(x['rule'].argmin())==int(y['rule'][ix].argmin()),
                   measured=0,abs_measurement_error=0.,exact_measured=0,top_same=True)
            if 'truth' in x or not raw:
                v,w=(x['truth'],y['truth'][ix]) if raw else (ua['rows'][t],ub['rows'][t][ix])
                assert v.shape==w.shape==(144,3)
                r.update(measured=144,abs_measurement_error=float((v-w).abs().max()),exact_measured=int((v==w).all(-1).sum()),
                         top_same=int(v[:,0].argmin())==int(w[:,0].argmin()))
            table.append(r)
    save_csv(ROOT/('z_action_match_'+mode+'.csv'),table)
    print(mode,'states',len(table),'reordered',sum(bool(r['order_changes']) for r in table),
          'max', {k:max(r[k] for r in table) for k in ['max_abs_x','max_abs_rule','abs_measurement_error']},
          'measures',sum(r['measured'] for r in table),'exact',sum(r['exact_measured'] for r in table))
    assert all(r['rule_action_same'] and r['top_same'] and r['measured']==r['exact_measured'] for r in table)
    assert len(table)==(384 if raw else 223)
if __name__=='__main__':run(sys.argv[1])

