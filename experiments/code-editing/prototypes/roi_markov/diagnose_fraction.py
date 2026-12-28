"""Reproduce exploratory paired comparisons for the frozen six-round run.

Uses only the archived files. Each comparison uses the same images for all
methods. No training, checkpoint selection or modification of old measurements.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch
from measure_fraction import gain, interval, write_csv
from audit import load, sha


def paired_grid(root):
    data = load(root/'prefix.json')
    selection = root/'frozen_selection.json'
    assert data['selection']==sha(selection)
    db = data['data']
    assert [r['name'] for r in db]==load(root/'hold/config.json')['names']
    assert len(db)==64
    records = {(r['name'],r['method']):r for folder in ('hold','supplement')
               for r in load(root/folder/'rows.json')}
    tags = list(load(selection)['checkpoints'])
    assert tags[0]=='P'
    def via(tag, key):
        return np.array([records[r['name'],tag+'_32'][key] for r in db])
    def at(tag, lengths):
        return np.array([r['traces'][tag]['sse'][str(n)] for r,n in zip(db,lengths)])
    base = np.array([r['baseline'] for r in db])
    grid, differences = [], []
    for s in db:
        name = s['name']
        assert math.isclose(s['baseline'],records[name,'L']['sse'],abs_tol=1.e-4,rel_tol=0)
        for tag in tags:
            tr=s['traces'][tag]
            a=tr['path']
            assert tr['n']==records[name,tag+'_32']['attempted']
            assert a[:tr['n']]==records[name,tag+'_32']['action_list']
            assert all(abs(d)==1 and 0<=i<81920 for i,d in a)
            assert len({i for i,d in a})==len(a)<=32
            assert len(a)>=16 or not records[name,'L']['predicted']
    p=via('P','attempted')
    old=at('P',p)
    old_sent=via('P','sse')
    for tag in tags:
        n=via(tag,'attempted')
        new=at(tag,n)
        assert np.max(abs(new-via(tag,'trial_sse'))) < 1.e-4
        for k in data['step_grid']:
            fixed=np.full(len(db),k)
            before=at('P',fixed)
            after=at(tag,fixed)
            lo,hi=interval(before,after)
            grid.append(dict(model=tag,cap=32,forced_edits=k,images=len(db),
                raw_gain=gain(base,after),relative_to_P=gain(before,after),paired_lo=lo,paired_hi=hi))
        if tag=='P':
            continue
        # The two orders of replacing action scores and actual edit counts
        # generally differ. Report both contrasts, plus their symmetric mean.
        new_at_old=at(tag,p)
        old_at_new=at('P',n)
        dx_old=gain(old,new_at_old)
        dx_new=gain(old_at_new,new)
        dy_old=gain(old,old_at_new)
        dy_new=gain(new_at_old,new)
        action=.5*(dx_old+dx_new)
        length=.5*(dy_old+dy_new)
        sent=gain(old_sent,via(tag,'sse'))
        raw=gain(old,new)
        assert abs(action+length-raw)<1.e-10
        matched=np.minimum(p,n)
        am,bm=at('P',matched),at(tag,matched)
        lo,hi=interval(am,bm)
        dl,dh=interval(old,new_at_old)
        differences.append(dict(model=tag,cap=32,images=len(n),same_lengths=int((p==n).sum()),
            mean_edits=float(n.mean()),mean_abs_change=float(abs(p-n).mean()),
            mean_common=float(matched.mean()),P_at_common=gain(base,am),new_at_common=gain(base,bm),
            change_common=gain(am,bm),common_lo=lo,common_hi=hi,
            P_at_P=gain(base,old),new_at_P=gain(base,new_at_old),
            P_at_new=gain(base,old_at_new),new_at_new=gain(base,new),
            action_at_P=dx_old,action_at_P_lo=dl,action_at_P_hi=dh,action_at_new=dx_new,
            duration_with_P=dy_old,duration_with_new=dy_new,
            action_avg=action,duration_avg=length,raw_change=raw,guard_change=sent-raw,sent_change=sent))
    write_csv(root/'fixed_length.csv',grid)
    write_csv(root/'paired_lengths.csv',differences)
    print('Action and count comparison',next(d for d in differences if d['model']==load(selection)['primary']))
    for k in data['step_grid']:
        print('fixed length', k, *(round(r['raw_gain'],4) for r in grid if r['forced_edits']==k))


def depth(root):
    labels=load(root/'encoded/labels.json')
    source=Counter(t for v in labels.values() if v['group']=='fit' and v['moves']
                   for t in range(len(v['moves'])+int(v['stop'])))
    assert sum(source.values())==10844
    added=Counter()
    overlap=Counter()
    summary=[]
    for row in load(root/'rounds.json'):
        tag=row['tag']
        folder=root/tag
        assert sha(folder/'labels.pt')==(folder/'pack.ok').read_text().strip()
        items=torch.load(folder/'labels.pt',weights_only=True,map_location='cpu')
        for name,r in items.items():
            p=labels[name]['moves']
            for j,t in enumerate(r['times']):
                added[t]+=1
                if t>=len(p) or sorted(p[:t])!=sorted(r['path'][:t]):
                    continue
                a,d=p[t]
                index=(a%256)*640+(a//256)*2+int(d>0)
                scores,ids=r['logits'][j],r['ids'][j]
                pred=int(ids[scores.argmax()])
                assert not bool(r['stop'][j])
                if not t:
                    assert index==pred
                    continue
                overlap['comparable']+=1
                overlap['different']+=int(index!=pred)
                overlap['outside']+=int(not ((ids==index)&scores.isfinite()).any())
        total=sum(source.values())+sum(added.values())
        late=lambda c:sum(c[t] for t in range(16,32))
        summary.append(dict(model=tag,original=sum(source.values()),student=sum(added.values()),
                combined=total,student_pct=100*sum(added.values())/total,
                initial_late=late(source),student_late=late(added),combined_late_pct=100*late(source+added)/total,
                **overlap))
    assert sum(added.values())==11665
    write_csv(root/'sample_depth.csv',[dict(edits=t,original=source[t],student=added[t],
        combined=source[t]+added[t]) for t in range(32)])
    write_csv(root/'mix_by_round.csv',summary)
    print('Data mix',summary[-1])


def leverage(root):
    variants=['P']+[r['tag'] for r in load(root/'rounds.json')]
    out=[]
    for split,folders in [('val',['parent']+[t+'/val' for t in variants[1:]]),
                          ('hold',['hold','supplement'])]:
        byname={}
        for folder in folders:
            for v in load(root/folder/'rows.json'):
                if v['method']=='L' or v['method'].endswith('_32'):
                    byname.setdefault(v['name'],{})[v['method'].split('_')[0]]=v['sse']
        n=len(byname)
        assert n==(16 if split=='val' else 64)
        l=np.array([r['L'] for r in byname.values()])
        y=np.array([[row[t] for t in variants] for row in byname.values()])
        # Check how much the measured gain and order change if any one
        # evaluation image is omitted. Do not retrain or change the lock.
        omitted=y.sum(0)[None,:]-y
        loo=10*np.log10((l.sum()-l[:,None])/omitted)
        wins=np.bincount(omitted[:,1:].argmin(1),minlength=len(variants)-1)
        top=float(np.sort(l)[-5:].sum()/l.sum())
        for j,t in enumerate(variants):
            out.append(dict(split=split,images=n,cap=32,model=t,top5_L_sse_share=top,
                full_gain=gain(l,y[:,j]),minimum=float(loo[:,j].min()),maximum=float(loo[:,j].max()),
                rounds_won_omitting_one=int(wins[j-1]) if j else ''))
    write_csv(root/'image_sensitivity.csv',out)


def subset_stability(root):
    """Show dataset-size variation at fixed checkpoints. No fitting or ranking."""
    items=load(root/'test/rows.json')
    def sse(tag):
        source=[r for r in items if r['method']==tag+'_32']
        assert [r['name'] for r in source]==load(root/'test/config.json')['names']
        return np.array([r['sse'] for r in source])
    base=sse('P')
    sel=load(root/'frozen_selection.json')
    rng=np.random.default_rng(20261228)
    rows=[]
    for n in (16,64):
        # Without replacement within each draw. Use the same subset of images
        # for every policy, never pick a model from these resampled images.
        take=np.stack([rng.choice(len(base),size=n,replace=False) for _ in range(10000)])
        for tag in (sel['primary'],sel['final']):
            new=sse(tag)
            delta=10*np.log10(base[take].sum(1)/new[take].sum(1))
            lo,med,hi=np.quantile(delta,[.025,.5,.975])
            rows.append(dict(model=tag,cap=32,subset=n,draws=len(take),full=gain(base,new),
                             q025=lo,median=med,q975=hi,positive=int((delta>0).sum())))
    write_csv(root/'subset_stability.csv',rows)
    print('Illustrative subsets',rows)


def cross_table(root):
    data=load(root/'contrast.json')
    assert data['selection']==sha(root/'frozen_selection.json')
    images=data['images']
    assert [r['name'] for r in images]==load(root/'hold/config.json')['names']
    assert len(images)==64
    base=np.array([r['base_sse'] for r in images])
    records={(r['name'],r['method']):r for r in load(root/'hold/rows.json')}
    out=[]
    for method in images[0]['crosses']:
        a,h=method.split('_')
        rows=[i['crosses'][method] for i in images]
        for image,r in zip(images,rows):
            assert r['fallback']==(r['trial_bytes']>image['reference_bytes'])
            assert r['sse']==(image['base_sse'] if r['fallback'] else r['trial_sse'])
            assert len({i for i,d in r['path']})==len(r['path'])<=32
            if a==h:
                old=records[image['name'],a+'_32']
                assert r['path']==old['action_list'] and r['trial_sha']==old['trial_sha']
                assert abs(old['trial_sse']-r['trial_sse'])<1.e-4
        own=np.array([i['crosses'][a+'_'+a]['sse'] for i in images])
        other=np.array([i['crosses']['P_'+h]['sse'] for i in images])
        raw=[r['trial_sse'] for r in rows]
        sse=[r['sse'] for r in rows]
        l,h1=interval(own,sse)
        al,ah=interval(other,sse)
        out.append(dict(actor=a,head=h,images=len(images),cap=32,
            mean_edits=np.mean([len(r['path']) for r in rows]),fallback=sum(r['fallback'] for r in rows),
            raw_gain=gain(base,raw),guarded_gain=gain(base,sse),
            vs_native_head=gain(own,sse),head_lo=l,head_hi=h1,
            vs_P_actor_same_head=gain(other,sse),actor_lo=al,actor_hi=ah))
    write_csv(root/'stop_cross.csv',out)
    epochs=[]
    for t in ('R04','R05','R06'):
        def result(ep):
            name=t+'_'+str(ep)
            assert data['actors'][name]==sha(root/t/'action'/('epoch_%03d.pt'%ep))
            for r in images:
                path=r['fixed'][name]['path']
                assert len(path)==len(r['crosses']['P_P']['path'])==len({i for i,d in path})
            return np.array([i['fixed'][name]['trial_sse'] for i in images])
        e12,e30=result(12),result(30)
        lo,hi=interval(e12,e30)
        epochs.append(dict(model=t,cap=32,images=len(images),raw_epoch12=gain(base,e12),
            raw_epoch30=gain(base,e30),raw_change=gain(e12,e30),lo=lo,hi=hi,
            improved=int((e30<e12).sum()),same=int((e30==e12).sum()),worse=int((e30>e12).sum())))
    write_csv(root/'epoch_length.csv',epochs)
    for r in epochs:
        print('epoch contrast',r)


def switch_table(root):
    saved=load(root/'prefix.json')['data']
    data=load(root/'switch.json')
    assert data['source']==sha(root/'prefix.json')
    assert data['primary']==load(root/'frozen_selection.json')['primary']
    assert [r['name'] for r in data['images']]==[r['name'] for r in saved]
    tags=['P',data['primary']]
    base=np.array([s['baseline'] for s in saved])
    out=[]
    for n in data['splits']:
        for first in tags:
            before=np.array([s['traces'][first]['sse'][str(n)] for s in saved])
            pts={}
            for second in tags:
                rows=[next(t for t in r['trials'] if t['first']==first and t['second']==second
                           and t['split']==n) for r in data['images']]
                for r,s in zip(rows,saved):
                    assert len({i for i,d in r['path']})==len(r['path'])==8
                    assert r['path'][:n]==s['traces'][first]['path'][:n]
                    if first==second:
                        assert r['path']==s['traces'][first]['path'][:8]
                        assert r['sse']['8']==s['traces'][first]['sse']['8']
                pts[second]=rows
            for end in (n+1,8):
                a,b=[np.array([t['sse'][str(end)] for t in pts[tag]]) for tag in tags]
                lo,hi=interval(a,b)
                out.append(dict(after=n,starting_policy=first,end=end,images=len(saved),
                    at_start=gain(base,before),P_gain=gain(base,a),primary_gain=gain(base,b),
                    change_P=gain(before,a),change_primary=gain(before,b),
                    primary_vs_P=gain(a,b),lo=lo,hi=hi,
                    P_improves=int((a<before).sum()),primary_improves=int((b<before).sum()),
                    better_than_P=int((b<a).sum()),same_as_P=int((b==a).sum()),worse_than_P=int((b>a).sum())))
    write_csv(root/'switch.csv',out)
    for r in out:
        if r['end']==8:
            print('common prefix',r['after'],r['starting_policy'],*(round(r[k],4) for k in (
                'at_start','P_gain','primary_gain','primary_vs_P','lo','hi')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    depth(root)
    leverage(root)
    paired_grid(root)
    cross_table(root)
    switch_table(root)
    subset_stability(root)
