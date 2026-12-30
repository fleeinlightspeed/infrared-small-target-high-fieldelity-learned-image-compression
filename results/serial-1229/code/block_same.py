"""Apply four credit formulas to each identical archive group, without training."""
from report import ROOT,save_csv,read
from block_archive import directory,ARMS
from credit_check import norm
import csv,sys,json
import numpy as np

def compare_credit():
    output=[];common=[];cost=[];summ=[]
    top=ROOT/'block_archive'
    for k in ARMS:
        rows=list(csv.DictReader((top/k/'epochs.csv').open(encoding='utf-8-sig')))
        if k=='A1':schedule={r['epoch']:r['schedule'] for r in rows}
        assert all(schedule[t['epoch']]==t['schedule'] for t in rows)
        common.append(rows[0]['prefix'])
        peak=max(rows,key=lambda t:float(t['gain']))
        def count(t):return sum(int(p[t]) for p in rows)
        d=dict(arm=k,n=len(rows),groups=count('groups'),suffixes=count('suffixes'),
                real_states=count('num_actual'),file_trials=count('trials'),identified_oversize=count('bytes'),
                no_trial=count('no_trial'),accepted=count('sent'),steps=count('updates'),
                peak_epoch=peak['epoch'],peak=peak['gain'],last=rows[-1]['gain'],
                last_lo=rows[-1]['lo'],last_hi=rows[-1]['hi'],last_delta=rows[-1]['delta'],
                time=sum(float(z['time']) for z in rows))
        assert count('sent')+count('bytes')+count('no_trial')==d['suffixes']
        cost.append(d)
        for n in range(1,9):
            with (directory(k)/f'groups-{n:02d}.jsonl').open() as f:
                items=[json.loads(line) for line in f]
            assert len(items)==583
            z=np.zeros((len(items),4,8));a=np.zeros_like(z,dtype=bool);v=np.zeros((len(items),8))
            for i,t in enumerate(items):
                z[i,:len(t['rewards'])]=t['rewards']
                a[i,:len(t['reached'])]=t['reached']
                v[i]=t['returned']
            fin=v-v.mean(-1,keepdims=True)
            for name,(how,gamma) in ARMS.items():
                wt=(gamma**np.arange(4))[None,:,None]
                if how=='step':
                    adv=(norm(z,a)*wt).sum(1)
                else:
                    adv=norm((z*wt).sum(1),a[:,0])
                if k==name:np.testing.assert_allclose(adv,[t['advantages'] for t in items],atol=1e-6)
                active=np.abs(adv)>1e-6;eligible=active & (np.abs(fin)>1e-6)
                constant=(v.max(1)==v.min(1))
                output.append(dict(source=k,epoch=n,formula=name,groups=len(z),nonzero=int(active.any(1).sum()),
                    same_final=int(constant.sum()),adv_when_same=int((active.any(1)&constant).sum()),
                    eligible=int(eligible.sum()),opposite=int(((adv*fin<0)&eligible).sum()),
                    missing=int((~active.any(1)&~constant).sum())))
    assert len(set(common))==1
    save_csv(top/'cost.csv',cost);save_csv(top/'same_inputs.csv',output)
    for name in ARMS:
        a=[f for f in output if f['formula']==name]
        t={k:sum(r[k] for r in a) for k in a[0] if k not in ['source','epoch','formula']}
        t.update(formula=name,opposite_rate=t['opposite']/t['eligible'])
        summ.append(t)
        print(name,'compared',t)
    save_csv(top/'same_formulas.csv',summ)
    print({k:sum(r[k] for r in cost) for k in ('n','suffixes','groups','real_states','file_trials','identified_oversize','no_trial','steps','time')})
if __name__=='__main__':compare_credit()

