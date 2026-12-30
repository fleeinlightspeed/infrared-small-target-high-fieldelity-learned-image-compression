"""First difference diagnostics, no training or selection. Historical masks and byte guard."""
from report import ROOT,load,aligned,save_csv,read,compare,ratio,vector
import numpy as np
from collections import defaultdict
dev=ROOT/'assets/recovered/roi-random-grpo-1228/primary'
def group(a,b):
    x=a['action_list'];y=b['action_list']
    if x==y:return 'equal'
    for i,(u,v) in enumerate(zip(x,y)):
        if u!=v:return ('one' if i==0 else 'two_four' if i<4 else 'five_eight' if i<8 else 'nine_plus')
    return 'prefix'
def compare_cycles():
    terms=defaultdict(list);pivots=[]
    for path in sorted(dev.glob('*')):
        seq=None;tag=path.name
        for epoch in range(1,31):
            doc=read(path/'epochs'/f'epoch_{epoch:03d}.json')
            fresh=doc['rows']
            assert len(fresh)==80 and doc['cap']==32 and not doc['roundtrip']
            for r in fresh:
                assert r['attempted']==len(r['action_list'])
                fallback=r['trial_bytes']>r['base_bytes']
                assert fallback==(r['reason']=='bytes')
                assert r['sse']==(r['base_sse'] if fallback else r['trial_sse'])
                assert r['sha']==(r['base_sha'] if fallback else r['trial_sha'])
            if seq is not None:
                for a,b in zip(seq,fresh):
                    assert a['name']==b['name'] and a['base_sse']==b['base_sse']
                    grp=group(a,b)
                    flip=(a['reason']=='bytes')!=(b['reason']=='bytes')
                    u=abs(a['sse']-b['sse']);v=abs(a['trial_sse']-b['trial_sse'])
                    if grp=='equal':assert a['trial_sha']==b['trial_sha'] and u==v==0
                    stats=[u,v,float(flip),u*float(flip),u*float(not flip),a['sha']!=b['sha']]
                    terms[(tag,grp)].append(stats);terms[('all',grp)].append(stats)
            seq=fresh
    for tag in sorted({a for a,b in terms}):
        entries={k:np.array(data) for (t,k),data in terms.items() if t==tag}
        whole=np.concatenate(list(entries.values()))
        assert len(whole)==(18560 if tag=='all' else 2320)
        early=np.concatenate([entries['one'],entries['two_four']])
        for typ,z in [*entries.items(),('first_four',early),('total',whole)]:
            row=dict(arm=tag,first_change=typ,records=len(z),share_pairs=len(z)/len(whole),
                       actual_different=int(z[:,5].sum()),total_absolute=z[:,0].sum(),
                       share_sse=z[:,0].sum()/whole[:,0].sum(),mean_absolute=z[:,0].mean(),
                       raw_mean=z[:,1].mean(),flips=int(z[:,2].sum()),flip_part=z[:,3].sum()/max(z[:,0].sum(),1.e-12),
                       share_without_flips=z[:,4].sum()/whole[:,4].sum())
            pivots.append(row)
            if tag=='all':
                print(typ,'{records} ({share_pairs:.2%}) SSE {share_sse:.2%} rawmean {raw_mean:.2f} avg {mean_absolute:.2f} flip {flips} {flip_part:.2%} excl {share_without_flips:.2%}'.format(**row))
    save_csv(ROOT/'roi_archive/first_difference.csv',pivots)
def test_rounds():
    base=load('E01','test')[0]
    changes=[]
    for family in 'NCMW':
        items=[]
        for i in (1,2):
            tag=family+'0'+str(i)
            f=dev/tag/'test/rows.json'
            r=read(f)
            aligned([a for a in r if a['method']=='L'],base,True)
            for k in ('Best_32','Last_32','Stable_32'):
                s=[a for a in r if a['method']==k]
                aligned(s,base)
                for a,b in zip(s,base):
                    assert (a['trial_bytes']>b['size'])==(a['reason']=='bytes')
                    assert a['sse']==(b['sse'] if a['reason']=='bytes' else a['trial_sse'])
                    assert a['sha']==(b['sha'] if a['reason']=='bytes' else a['trial_sha'])
                if k=='Best_32':items.append(s)
        a,b=items;d=compare(a,b)
        before=ratio(vector(a,'trial_sse').sum(),vector(b,'trial_sse').sum())
        u=np.array([x['trial_bytes']-y['size'] for x,y in zip(a,base)])
        v=np.array([x['trial_bytes']-y['size'] for x,y in zip(b,base)])
        x=vector(a);y=vector(b)
        moved=np.where((u<=0)&(v>0),1,np.where((u>0)&(v<=0),-1,0))
        loss1=x-vector(a,'trial_sse');loss2=y-vector(b,'trial_sse')
        diff=(loss2-loss1)
        assert abs((y.sum()-x.sum())-(vector(b,'trial_sse').sum()-vector(a,'trial_sse').sum())-diff.sum())<1.e-7
        row=dict(arm=family,trial_change=before,delta=d['delta'],lo=d['lo'],hi=d['hi'],
           guard_change=d['delta']-before,over_first=int((u>0).sum()),over_next=int((v>0).sum()),
           one_first=int((u==1).sum()),one_next=int((v==1).sum()),both=int(((u>0)&(v>0)).sum()),
           to_fallback=int((moved==1).sum()),from_fallback=int((moved==-1).sum()),new_fallback_net=(y-x)[moved==1].sum(),
           restored_net=(y-x)[moved==-1].sum(),same_guard_net=(y-x)[moved==0].sum(),
           all_diff_sse=(y-x).sum(),guard_cost_increase=diff.sum(),
           trial_diff_sse=vector(b,'trial_sse').sum()-vector(a,'trial_sse').sum())
        changes.append(row)
        print(family,'{trial_change:+.4f} dB -> {delta:+.4f} over {over_first} to {over_next} of which +1 = {one_next} switched +{to_fallback} -{from_fallback}'.format(**row))
    save_csv(ROOT/'roi_archive/guard_changes.csv',changes)
if __name__=='__main__':
    compare_cycles()
    test_rounds()
