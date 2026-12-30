"""Reconstruct both rounds' realized rewards and compare paired runs to old trajectories."""
from report import ROOT,read,load,save_csv,aligned,compare
from block_archive import scheduled,directory,check
from check_legacy import hashfile
import torch,sys,numpy as np,json
from collections import Counter

def test(k):
    arm='A'+k[-1];original=directory(arm);cur=ROOT/'runs'/k/'fit'
    before,after=[read(p/'config.json') for p in [original,cur]]
    diff=[f for f in set(before)|set(after) if before.get(f)!=after.get(f)]
    assert set(diff)<={'schedule_digest','epochs'},diff
    sched=list(scheduled(after['planned'],after['seed'],2))
    assert len(sched)==2 and after['epochs']==2
    h=read(cur/'history.json');assert len(h)==3
    tensors=lambda p:torch.load(p,map_location='cpu',weights_only=True)
    assert hashfile(cur/'actor-00.pt')==hashfile(original/'actor-00.pt')
    l,ref=load('E00','hold')
    aligned(ref,read(cur/'hold-00.json'),True)
    entries=[];examples=[]
    for ep in (1,2):
        step=h[ep]
        f=step['checkpoint']
        x,y=[tensors(p/f) for p in (original,cur)]
        assert set(x)==set(y)
        max_change=max((x[name]-y[name]).abs().max().item() for name in x)
        changed=sum(not torch.equal(x[name],y[name]) for name in y)
        a,b=[[json.loads(t) for t in (folder/('groups-%02d.jsonl'%ep)).read_text().splitlines()] for folder in (original,cur)]
        assert len(a)==len(b)==583
        full=Counter();peaks=Counter()
        first={'first_changed_outcome':None,'first_changed_advantage':None,'first_group_drift_delta':None}
        for i,(u,v) in enumerate(zip(a,b)):
            assert (v['name'],v['requested'],v['seed'])==sched[ep-1][i]
            assert all(u[tag]==v[tag] for tag in ('name','seed','requested','bytes_L','L_sha'))
            ee=check(v,arm)
            peaks['recalculated_abs_error']=max(peaks['recalculated_abs_error'],ee['error'])
            for f0 in ('trials','real_states'):full[f0]+=v[f0]
            for f0 in ('steps','quality','returned','rewards','advantages','depth','drift','delta_drift','selected','sent_sha','reached'):
                full[f0]+=int(u[f0]!=v[f0])
            # The rollout can end at different depths, but credit and delivery are always 8-way.
            du=np.abs(np.asarray(u['advantages'])-np.asarray(v['advantages']))
            peak=float(du.max())
            peaks['peak_adv_difference']=max(peak,peaks['peak_adv_difference'])
            full['adv_diff_gt_1e_6']+=int(np.sum(du>1e-6))
            diff_out=sum(x!=y for x,y in zip(u['sent_sha'],v['sent_sha']))
            if i==0:
                first['first_group_drift_delta']=float(np.max(np.abs(np.asarray(u['drift'])-np.asarray(v['drift']))))
            for field,did in [('first_changed_outcome',diff_out),('first_changed_advantage',peak>1e-6)]:
                if did and first[field] is None:first[field]=i+1
            full['suffix_changed']+=diff_out
            full['bytes']+=ee['bytes'];full['no_trial']+=ee['no_trial']
            if peak>1e-6 or diff_out:
                examples.append(dict(arm=k,epoch=ep,index=i+1,name=u['name'],changed_packets=diff_out,
                                     max_delta_advantage=peak,old_depth=u['depth'],new_depth=v['depth']))
        assert full['trials']==step['trial_files'] and full['real_states']==step['real_states']
        assert step['updates']==len(read(cur/('updates-%02d.json'%ep)))==73
        assert step['updates']*after['passes']==146 and full['trials']+full['no_trial']==4664
        old,now=[read(folder/('hold-%02d.json'%ep))for folder in (original,cur)]
        aligned(l,now)
        assert all(z['size']<=z['L_size']==r['size'] and z['L_sha']==r['sha'] for z,r in zip(now,l))
        vs_l=compare(l,now);vs_ref=compare(ref,now);vs_old=compare(old,now)
        row=dict(arm=k,source=arm,epoch=ep,groups=583,suffixes=4664,updates=146,total_tensors=len(x),changed_tensors=changed,
          tensor_max_change=max_change,hold_same=vs_old['identical'],gain=vs_l['delta'],replay_gap=vs_old['delta'],
          delta=vs_ref['delta'],lo=vs_ref['lo'],hi=vs_ref['hi'],**full,**peaks,**first)
        entries.append(row)
        print(k,ep,'new score %.5f'%row['gain'],'hold same',row['hold_same'],'adv entries >1e-6',row['adv_diff_gt_1e_6'],
               'files changed',row['suffix_changed'],'peak weight %.3g'%max_change,'credit err %.2g'%row['recalculated_abs_error'])
    save_csv(cur/'new_pair_check.csv',entries)
    if examples:save_csv(cur/'mismatch.csv',examples)
    (cur/'replayed.json').write_text(json.dumps(entries,indent=2)+'\n')
    combined=[r for s in sorted((ROOT/'runs').glob('B0?/fit/replayed.json')) for r in read(s)]
    save_csv(ROOT/'block_repeat.csv',combined)

if __name__=='__main__':test(sys.argv[1])

