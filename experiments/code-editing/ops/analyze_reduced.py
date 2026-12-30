"""Verify final rows and report paired uncertainty, size-stratified errors and per-frame risks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from report_reduced import combine, stats


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def gain(x,y):
    return float(10*np.log10(x/y)) if min(x,y)>0 else None


def analyze(folder,output):
    output.mkdir(exist_ok=True,parents=True)
    meta = json.loads((folder/'config.json').read_text())
    summary = json.loads((folder/'summary.json').read_text())
    table = combine([folder])
    keys = ['L']+[j['name'] for j in meta['jobs']]
    assert keys==list(table)
    names = meta['names']
    n = len(names)
    assert names==list(table['L'])
    frames,risks,by_size,overall = [],[],[],[]
    paired = list(stats(table))
    random = np.random.default_rng(129)
    draws = random.multinomial(n,np.ones(n)/n,size=5000)
    for r in paired:
        k = r['method']
        rows = table[k]
        ref = table[r['reference']]
        data = summary[k]
        assert data['images']==n and data['bytes']==r['bytes']
        assert abs(data['gain']-r['gain_dB'])<1.e-7
        assert abs(data['bg_change']-r['bg_delta_dB'])<1.e-7
        assert abs(data['mean_ms']-r['mean_ms'])<1.e-7
        assert data['worse']==r['worse'] and data['oversize']==0
        ms = np.array([rows[name]['seconds']*1000 for name in names])
        refms = np.array([ref[name]['seconds']*1000 for name in names])
        reduction = 100*(1-ms.mean()/refms.mean())
        lo,hi = np.percentile(100*(1-(draws@ms)/(draws@refms)),[2.5,97.5])
        ratios,inst,baseline_inst = [],[],[]
        for name in names:
            b,t,p = table['L'][name],rows[name],ref[name]
            assert t['target']==b['target'] and t['predicted']==b['predicted']
            assert len(t['objects'])==len(b['objects'])
            assert sum(o['area'] for o in t['objects'])==t['target']
            assert abs(sum(o['sse'] for o in t['objects'])-t['sse'])<1.e-6
            assert t['size']<=b['size']
            assert 0<=t['edits']<=t.get('attempted',0)<=t.get('planned',0)<=t.get('decisions',0)<=32
            ratio = (t['sse']+t['bg'])/(b['sse']+b['bg'])
            ratios.append(ratio)
            if t['reason']=='accepted':
                assert t['size']==t['trial_bytes'] and t['edits']>0
            else:
                assert b['sha']==t['sha'] and t['edits']==0
            for u,v in zip(b['objects'],t['objects']):
                assert (u['id'],u['area'],u['missed'])==(v['id'],v['area'],v['missed'])
                inst.append(v)
                baseline_inst.append(u)
            frame = dict(name=name,method=k,reference=r['reference'],target_pixels=t['target'],
                         bytes=t['size'],bytes_L=b['size'],bits_per_pixel=t['size']/8192,
                         g_s=t['reconstructions'],ms=1000*t['seconds'],edits=t['edits'],
                         reason=t['reason'],target_sse=t['sse'],target_sse_L=b['sse'],
                         target_sse_ref=p['sse'],target_gain_dB=gain(b['sse'],t['sse']),
                         bg_gain_dB=gain(b['bg'],t['bg']),full_sse_ratio=ratio,
                         exceeds_full_limit=int(ratio>1.01),gt_worse_than_L=int(t['sse']>b['sse']),
                         same_as_ref=int(t['sha']==p['sha']),sha256=t['sha'])
            frames.append(frame)
            if ratio>1.01 or t['sse']>b['sse']:
                risks.append(frame)
        buckets = {'all':lambda o:True,'area_1_16':lambda o:o['area']<=16,
                   'area_17_64':lambda o:16<o['area']<=64,'area_65_plus':lambda o:o['area']>64,
                   'missed':lambda o:o['missed'],'detected':lambda o:not o['missed']}
        for label,include in buckets.items():
            sel = [j for j,o in enumerate(inst) if include(o)]
            if not sel:
                continue
            def sum_key(group,key):
                return sum(group[j][key] for j in sel)
            def err(group):
                return sum(group[j]['sse']/group[j]['area'] for j in sel)
            unit = gain(err(baseline_inst),err(inst))
            pool = gain(sum_key(baseline_inst,'sse'),sum_key(inst,'sse'))
            by_size.append(dict(method=k,subset=label,instances=len(sel),pixels=sum_key(inst,'area'),
                                instance_gain_dB=unit,pixel_gain_dB=pool))
            key = {'all':'instance','area_1_16':'small','missed':'miss'}.get(label)
            if key:
                assert abs(data[key]-summary['L'][key]-unit)<1.e-6
                r[key+'_gain_dB'] = unit
            if label=='all':
                assert abs(pool-r['gain_dB'])<1.e-6
        r.update(speedup_pct=reduction,speedup_lo95=lo,speedup_hi95=hi,
                 worst_full_ratio=max(ratios),full_delta_dB=data['full']-summary['L']['full'],
                 distinct_files=n-r['same_file_as_ref'],unchanged=sum(v['edits']==0 for v in rows.values()))
        overall.append(r)
    write(output/'summary.csv',overall)
    write(output/'instances.csv',by_size)
    write(output/'per-image.csv',frames)
    if risks:
        write(output/'exceptions.csv',risks)
    print('Verified',len(keys),'methods,',n,'images,',len(frames),'rows,',len(risks),'flagged method/image pairs')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    analyze(a.folder,a.out)
