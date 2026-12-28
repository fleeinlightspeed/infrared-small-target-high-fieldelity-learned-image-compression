"""Recompute byte and quality metrics for frozen DAgger policies from actual files.

Works on the archived CPU evidence. Annotations are used only to check the
post-selection measurements. Each bootstrap replicate resamples whole images
in pairs, rather than pixels, with the same indices for all methods.
"""
import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from audit import load, sha


def write_csv(file, rows):
    with file.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_folder(folder, weights, baseline, split):
    config = load(folder/'config.json')
    assert config['group']==split
    assert set(config['names'])==set(baseline)
    if split=='test':
        assert list(baseline)==config['names']
    for name, key in config['weights'].items():
        assert weights[name]==key
    results = load(folder/'rows.json')
    expected = ['L']+config['variants']
    records = {tag:[] for tag in expected}
    assert len(results)==len(expected)*len(baseline)
    for i, name in enumerate(config['names']):
        group = results[i*len(expected):(i+1)*len(expected)]
        assert [r['method'] for r in group]==expected
        ref = group[0]
        assert ref['sha']==baseline[name]['sha']
        assert ref['size']==int(baseline[name]['size'])
        if 'luma_sha' in baseline[name]:
            assert ref['luma_sha']==baseline[name]['luma_sha']
            for k in ('sse','bg','target'):
                assert math.isclose(ref[k], float(baseline[name][k]),rel_tol=1.e-10,abs_tol=1.e-8)
        directory = folder/'frames'
        stem = Path(name).stem
        assert load(directory/(stem+'.json'))==group
        for row in group:
            tag = row['method']
            assert row['name']==name and row['target']==ref['target']
            assert math.isclose(sum(v['sse'] for v in row['objects']),row['sse'],rel_tol=1.e-10)
            assert sum(v['area'] for v in row['objects'])==row['target']
            path = directory/(stem+'_'+tag+'.flx')
            assert path.read_bytes()[:4]==b'FLX1' and sha(path)==row['sha']
            assert path.stat().st_size==row['size']<=ref['size']
            if tag!='L':
                cap = int(tag.split('_')[1])
                edits = row['action_list']
                assert len(set(i for i,d in edits))==row['attempted']==len(edits)<=cap
                assert all(0<=i<81920 and abs(d)==1 for i,d in edits)
                fallback = row['trial_bytes']>ref['size']
                assert (row['reason']=='bytes')==fallback
                assert (row['reason']=='stop')==(len(edits)==0)
                assert row['edits']==(0 if fallback else len(edits))
                assert row['sha']==(ref['sha'] if fallback else row['trial_sha'])
                assert row['size']==(ref['size'] if fallback else row['trial_bytes'])
                assert row['sse']==(ref['sse'] if fallback else row['trial_sse'])
                assert row['bg']==(ref['bg'] if fallback else row['trial_bg'])
            records[tag].append(row)
    return records


def gain(x, y):
    return 10.*math.log10(sum(x)/sum(y))


@lru_cache(maxsize=1)
def resampling(n):
    # One row per resample. Multinomial counts implement sampling with replacement.
    return np.random.default_rng(20261228).multinomial(n,np.full(n,1./n),size=10000).astype(np.float64)


def interval(x, y):
    weights = resampling(len(x))
    totals = weights@np.stack((x,y),axis=1)
    ratios = 10*np.log10(totals[:,0]/totals[:,1])
    return np.quantile(ratios,[.025,.975]).tolist()


def values(arr,key):
    return np.asarray([v[key] for v in arr],dtype=np.float64)


def by_object(arr, mode):
    return [obj['sse']/obj['area'] for row in arr for obj in row['objects']
            if mode=='all' or (mode=='small' and obj['area']<=16)
            or (mode=='missed' and obj['missed'])]


def metrics(split, group, prior=None):
    base = group['L']
    x = values(base,'sse')
    bg0 = values(base,'bg')
    target_count = int(values(base,'target').sum())
    base_psnr = 10*math.log10(255**2*target_count/x.sum())
    old = group if prior is None else prior
    out=[]
    for variant,arr in group.items():
        if variant=='L':
            continue
        tag,budget = variant.split('_')
        compare = old['P_'+budget]
        assert [r['name'] for r in arr]==[r['name'] for r in compare]
        y,trial,y0 = values(arr,'sse'),values(arr,'trial_sse'),values(compare,'sse')
        lo,hi=interval(x,y)
        plo,phi=interval(y0,y)
        lengths=values(arr,'size')
        prior_bytes=values(compare,'size')
        delta=lengths-values(base,'size')
        assert delta.max()<=0
        by_target = {}
        for mode in ('all','small','missed'):
            a,b = by_object(base,mode),by_object(arr,mode)
            assert len(a)==len(b)
            by_target[mode+'_count']=len(a)
            by_target[mode+'_gain_db']=gain(a,b) if a and sum(a)>0 and sum(b)>0 else None
        no_detection = values(base,'predicted')==0
        assert all(r['sha']==ref['sha'] for r,ref,empty in zip(arr,base,no_detection) if empty)
        g=gain(x,y)
        out.append(dict(split=split,model=tag,cap=int(budget),images=len(arr),target_px=target_count,
                    baseline_db=base_psnr,target_db=base_psnr+g,gain_db=g,ci_lo=lo,ci_hi=hi,
                    change_vs_P=gain(y0,y),paired_lo=plo,paired_hi=phi,
                    bg_db=gain(bg0,values(arr,'bg')),full_db=gain(bg0+x,values(arr,'bg')+y),
                    trial_db=gain(x,trial),baseline_bytes=int(values(base,'size').sum()),
                    bytes=int(lengths.sum()),byte_delta=int(delta.sum()),
                    bpp=8*float(lengths.mean())/65536,larger_than_L=int((delta>0).sum()),
                    byte_change_vs_P=int((lengths-prior_bytes).sum()),larger_than_P=int((lengths>prior_bytes).sum()),
                    trial_byte_delta=int((values(arr,'trial_bytes')-values(base,'size')).sum()),
                    fallback=sum(r['reason']=='bytes' for r in arr),
                    improved=int((y<x).sum()),same=int((y==x).sum()),worse=int((y>x).sum()),
                    plus2=int(((x>0)&(y<=x*10**(-.2))).sum()),
                    improved_vs_P=int((y<y0).sum()),same_vs_P=int((y==y0).sum()),worse_vs_P=int((y>y0).sum()),
                    no_move=int((values(arr,'attempted')==0).sum()),no_detection=int(no_detection.sum()),
                    avg_attempted=float(values(arr,'attempted').mean()),avg_sent=float(values(arr,'edits').mean()),
                    policy_ms=float(values(arr,'rollout').mean()*1000),
                    **by_target))
    return out


def compare_recorded(stats, saved):
    for r in stats:
        orig=saved[r['model']+'_'+str(r['cap'])]
        for k,v in [('target_db','target'),('gain_db','gain'),('bg_db','bg_delta'),
                    ('trial_db','trial_gain'),('bytes','bytes'),('byte_delta','delta_bytes'),
                    ('fallback','fallback'),('improved','better'),('worse','worse')]:
            assert math.isclose(r[k],orig[v],abs_tol=1.e-8,rel_tol=1.e-10), (k,r[k],orig[v])


def run(root):
    protocol = load(root/'protocol.json')
    rounds = load(root/'rounds.json')
    roster = {r['tag']:r['checkpoint'] for r in rounds}
    roster['P'] = protocol['parent']
    labels = load(root/'encoded/labels.json')
    ref = {split:{n:dict(sha=r['original_sha'],size=r['base_size'])
                  for n,r in labels.items() if r['group']==split} for split in ('val','hold')}
    ref['test'] = {r['name']:r for r in load(root/'parent/test_L.json')}
    parent = load(root/'parent/rows.json')
    old = {m:[r for r in parent if r['method']==m] for m in ('L','P_8','P_32')}
    output = metrics('val', old)
    compare_recorded(output,load(root/'parent/summary.json'))
    packets = 0
    for row in rounds:
        folder=root/row['tag']/'val'
        data=verify_folder(folder,roster,ref['val'],'val')
        assert [r['sha'] for r in old['L']]==[r['sha'] for r in data['L']]
        packets+=sum(map(len,data.values()))
        stats=metrics('val',data,old)
        compare_recorded(stats,load(folder/'summary.json'))
        assert all(abs(r['gain_db']-row['val'+str(r['cap'])])<1.e-7 for r in stats)
        output+=stats
    if (root/'frozen_selection.json').exists():
        lock=load(root/'frozen_selection.json')
        assert lock['checkpoints']==roster
        assert len(rounds)==protocol['rounds']
        eligible=set([lock['parent'],lock['primary'],lock['final']])
        for split in ('hold','test'):
            folder=root/split
            if not (folder/'summary.json').exists():
                continue
            data=verify_folder(folder,roster,ref[split],split)
            assert set(data)=={'L'}|{t+'_'+str(k) for t in eligible for k in lock[split+'_steps']}
            packets+=sum(map(len,data.values()))
            if split=='hold':
                previous=load(root/'parent/hold_rows.json')
                for tag,rs in data.items():
                    if tag=='L' or tag.startswith('P_'):
                        archived=[r for r in previous if r['method']==tag]
                        for field in ('sha','sse','bg','action_list'):
                            assert [r[field] for r in rs]==[r[field] for r in archived]
            stats=metrics(split,data)
            compare_recorded(stats,load(folder/'summary.json'))
            output+=stats
            if split=='hold' and (root/'supplement/summary.json').exists():
                # Additional developer-set comparison requested after seeing the
                # first three validation rounds. Never changes the frozen lock.
                other=verify_folder(root/'supplement',roster,ref[split],split)
                remaining=set(roster)-eligible
                assert set(other)=={'L'}|{t+'_'+str(k) for t in remaining for k in (8,32)}
                for field in ('sha','size','sse','bg','luma_sha'):
                    assert [r[field] for r in data['L']]==[r[field] for r in other['L']]
                packets+=sum(map(len,other.values()))
                extra=metrics(split,other,data)
                compare_recorded(extra,load(root/'supplement/summary.json'))
                output+=extra
            if split=='test':
                rest={k:v[32:] for k,v in data.items()}
                assert len(rest['L'])==632
                output+=metrics('test632',rest)
    order={'val':0,'hold':1,'test':2,'test632':3}
    output.sort(key=lambda r:(order[r['split']],r['model'],r['cap']))
    write_csv(root/'scores.csv',output)
    status=dict(verified_flx=packets,results=len(output),
                test_images=sum(r['images'] for r in output if r['split']=='test' and r['model']=='P' and r['cap']==32),
                oversized=sum(r['larger_than_L'] for r in output))
    print(json.dumps(status))
    (root/'measurements.json').write_text(json.dumps(status,indent=2))
    for r in output:
        if r['cap']==32:
            print(r['split'],r['model'],*(round(r[k],5) for k in
                ('gain_db','change_vs_P','paired_lo','paired_hi','trial_db','bg_db','byte_delta')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
