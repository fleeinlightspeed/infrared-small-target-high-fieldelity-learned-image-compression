"""Assess selection effects from the 8 historical DAgger action branches in isolation."""
from report import ROOT,read,load,aligned,save_csv,vector,ratio,compare
import numpy as np
def run():
    dev=ROOT/'assets/recovered/roi-random-grpo-1228/primary'
    base=load('E01','test')[0]
    hold=load('E00','hold')[0]
    history=ROOT.parent/'strategy-review-1228/evidence/roi-dagger30-1228/run1/test'
    P=[x for x in read(history/'rows.json') if x['method']=='P_32']
    aligned(base,P)
    hd={r['name']:r['sha'] for r in hold}
    configs={};results=[];pairs=[];dev_stats=[];selected={}
    rng=np.random.default_rng(1229)
    indices=np.stack([rng.permutation(80) for _ in range(500)]).reshape(500,5,16)
    for folder in sorted(dev.glob('*')):
        k=folder.name
        rule=read(folder/'criterion.json');cfg=read(folder/'action/config.json')
        lock=read(folder/'selection.json');job=read(folder/'test/config.json')
        configs[k]=cfg
        assert cfg['epochs']==rule['epochs']==30 and rule['cap']==32
        assert cfg['demos']==10844 and len(cfg['names'])==563 and cfg['student_per_epoch']==2711
        assert cfg['total_per_epoch']==13555 and cfg['visit_sizes']==[3603]*int(k[2])
        assert len(rule['val'])==80 and not set(rule['val'])&set(cfg['names'])
        assert set(hd)<=set(rule['val'])
        if results:assert prior==rule['val']
        prior=rule['val']
        sses=[];ratings=[];hashes=[]
        for i in range(1,31):
            item=read(folder/'epochs'/f'epoch_{i:03d}.json')
            rows=item['rows']
            assert len(rows)==80 and [r['name'] for r in rows]==rule['val']
            assert all(r['size']<=r['base_bytes'] for r in rows)
            assert all(hd.get(r['name'],r['base_sha'])==r['base_sha'] for r in rows)
            bb,s=vector(rows,'base_sse'),vector(rows)
            val=ratio(bb.sum(),s.sum())
            assert abs(val-lock['stats'][i-1]['gain'])<1.e-9
            ratings.append(val);sses.append(s);hashes.append(item['policy_sha'])
            dev_stats.append(dict(tag=k,epoch=i,gain=val,hold_gain=ratio(sum(r['base_sse'] for r in rows if r['name'] in hd),
                    sum(r['sse'] for r in rows if r['name'] in hd)),stream_count=sum(r['size']>0 for r in rows),
                    roundtrip=item['roundtrip'],policy_sha=item['policy_sha']))
        files=read(folder/'test/rows.json')
        ref=[x for x in files if x['method']=='L']
        aligned(ref,base,True)
        by={name:[x for x in files if x['method']==name] for name in job['variants']}
        stable=int(np.argmax(np.convolve(ratings,np.ones(5)/5,'valid')))+3
        pick=dict(best=int(np.argmax(ratings))+1,last=30,stable=stable)
        S=np.array(sses)
        # Select on the 64 training folds and score on the held 16. Each
        # repetition contributes an out-of-fold prediction for all 80 images.
        held=S[:,indices].sum(-1)
        chosen=np.argmin(S.sum(-1)[:,None,None]-held,axis=0)
        cv=np.take_along_axis(held,chosen[None],axis=0)[0].sum(-1)
        cv_gain=ratio(S[-1].sum(),cv)
        d=dict(tag=k,seed=cfg['seed'],visits=sum(cfg['visit_sizes']),init=cfg['init_trainable_sha'],
               validation_delta=ratings[pick['best']-1]-ratings[-1],out_of_fold=float(cv_gain.mean()),
               cv_p05=float(np.quantile(cv_gain,.05)),cv_p95=float(np.quantile(cv_gain,.95)))
        for key,t in pick.items():
            assert t==lock[key] and hashes[t-1]==lock[key+'_sha']==job['weights'][key.title()]
            m=by[key.title()+'_32']
            aligned(base,m)
            assert all(r['size']<=q['size'] for r,q in zip(m,base))
            d[key+'_epoch']=t;d[key+'_gain']=ratio(vector(base).sum(),vector(m).sum())
            d[key+'_val']=ratings[t-1]
            selected[k,key]=m
            pairs.append(dict(tag=k,entry=key,against='P',**compare(P,m)))
        d['test_delta']=d['best_gain']-d['last_gain']
        results.append(d)
        print(k,'best',pick['best'],'val Δ %.4f out-of-fold %.4f test Δ %.4f'%(d['validation_delta'],d['out_of_fold'],d['test_delta']))
    assert len(results)==8
    for j in '12':
        assert len({configs[q+'0'+j]['init_trainable_sha'] for q in 'CNM'})==1
        for a,b in [('N','C'),('M','N'),('W','M')]:
            x,y=a+'0'+j,b+'0'+j
            pairs.append(dict(tag=x,entry='last',against=y,**compare(selected[y,'last'],selected[x,'last'])))
    for a in 'CNMW':
        pairs.append(dict(tag=a+'02',entry='last',against=a+'01',**compare(selected[a+'01','last'],selected[a+'02','last'])))
    save_csv(ROOT/'roi_random_peaks.csv',results);save_csv(ROOT/'roi_random_pairs.csv',pairs)
    save_csv(ROOT/'roi_random_epochs.csv',dev_stats)
    print('means',*[round(np.mean([t[v] for t in results]),5) for v in ['validation_delta','out_of_fold','test_delta']])
if __name__=='__main__':run()
