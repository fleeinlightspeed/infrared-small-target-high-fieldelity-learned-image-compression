"""Recompute real-file metrics and paired block diagnostics from the archived ledger."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np

from audit_block_grpo import close, digest, load, write


def gain(before,after):
    return 10*math.log10(before/after) if min(before,after)>0 else None


def interval(row,col,first,second,draws,*,log=True):
    """First = baseline SSE. Resample images as clusters for tiny objects."""
    before=np.asarray(first,dtype=np.float64)
    after=np.asarray(second,dtype=np.float64)
    def effect(x,y):
        return 10*np.log10(x/y) if log else y-x
    a=draws@before
    b=draws@after
    valid=(a>0)&(b>0) if log else np.ones(len(a),bool)
    row[col]=row[col+'_lo']=row[col+'_hi']=None
    if (not log) or min(before.sum(),after.sum())>0:
        row[col]=float(effect(before.sum(),after.sum()))
        if valid.any():
            lo,hi=np.percentile(effect(a[valid],b[valid]),[2.5,97.5])
            row.update({col+'_lo':float(lo),col+'_hi':float(hi)})


def micro(r):
    return sum(o['sse']/o['area'] for o in r['objects'] if o['area']<=16)


def per_object(r):
    return sum(o['sse']/o['area'] for o in r['objects'])


def missed(r):
    return sum(o['sse'] for o in r['objects'] if o['missed'])


def check_trace(key,r,l,job):
    assert r['name']==l['name'] and r['method']==key
    assert r['size']<=l['size'] and r['target']==l['target'] and r['predicted']==l['predicted']
    assert len(r['sha'])==len(r['luma_sha'])==64
    assert [(o['id'],o['area'],o['missed']) for o in r['objects']]==[
             (o['id'],o['area'],o['missed']) for o in l['objects']]
    close(r['sse'],sum(o['sse'] for o in r['objects']))
    if key=='L':
        assert not r['edits'] and not r['reconstructions']
        return
    assert r['criterion']=='roi'
    assert r['reconstructions']==int(job['observation']=='initial' and l['predicted']>0)
    assert r['observation']==job['observation'] and not r['measured_guard']
    assert 0<=r['edits']<=r['attempted']<=r['planned']<=r['decisions']<=32
    assert (r['sha']==l['sha'])==(r['edits']==0)==(r['reason']!='accepted')
    if not r['edits']:
        assert l['luma_sha']==r['luma_sha'] and l['sse']==r['sse']
    else:
        assert r['trial_bytes']==r['size'] and r['edits']==r['attempted']
        close(r['pre_bytes_sse'],r['sse'],.003)
    assert (r['trial_bytes']>l['size'])==(r['reason']=='bytes')
    blocks=r['blocks']
    assert len(blocks)==r['passes']<=4
    assert sum(b['edits'] for b in blocks)==r['planned']
    assert sum(b['decisions'] for b in blocks)==r['decisions']
    prior_target,prior_roi=l['sse'],l['roi_sse']
    moves={}
    hit=0
    for i,b in enumerate(blocks):
        assert b['block']==i+1 and b['decisions']==b['edits']+int(b['stop'])<=8
        assert len(b['actions'])==b['edits']
        close(b['start_target'],prior_target,.003)
        close(b['start_roi'],prior_roi,.003)
        for k,s in b['actions']:
            assert 0<=k<320*256 and abs(s)==1 and k not in moves
            moves[k]=s
        if 'end_target' not in b:
            assert i+1==len(blocks)
            continue
        n=b['kept_at_endpoint']
        assert len(moves)-b['edits']<n<=len(moves)
        assert sorted([list(p) for p in list(moves.items())[:n]])==b['cumulative_edits']
        if n==r['attempted']:
            close(b['end_target'],r['pre_bytes_sse'])
            hit+=1
        if job['observation']=='initial':
            assert b['initial_error_roi']<1.e-3
        prior_target,prior_roi=b['end_target'],b['end_roi']
    assert hit==int(r['attempted']>0)


def load_table(folder,selection):
    meta=load(folder/'config.json')
    audit=load(folder/'audit.json')
    assert digest(folder/'rows.json')==audit['rows']
    names=meta['names']
    jobs={j['name']:j for j in meta['jobs']}
    keys=['L',*jobs]
    assert len(names)==len(set(names)) and audit['files']==len(names)*len(keys)
    assert audit['above_L']==0 and meta['manifest']==audit['manifest']
    if selection:
        assert meta['manifest']==selection['manifest_sha256']
        assert list(jobs)==selection['run_names'] and meta['config']==selection['template']
        if meta['split']=='dev':
            assert names==selection['hold']+selection['val']
        if meta['split']=='val':
            assert names==selection['val']
        if meta['split']=='test':
            assert len(names)==664 and audit['matched']['L']==664
            assert not (set(names)&set(selection['val']+selection['hold']))
            assert len(audit['differences'])+sum(audit['matched'].values())==664*3
            assert hashlib.sha256(json.dumps(names).encode()).hexdigest()==selection['test_name_digest']
    raw=load(folder/'rows.json')
    table=defaultdict(dict)
    for i,n in enumerate(names):
        subset=raw[i*len(keys):(i+1)*len(keys)]
        assert [r['method'] for r in subset]==keys
        for k,r in zip(keys,subset):
            assert r['name']==n
            check_trace(k,r,subset[0],jobs.get(k))
            table[k][n]=r
    assert len(raw)==audit['files'] and list(table)==keys
    for k in table:
        assert sum(r['size'] for r in table[k].values())==audit['bytes'][k]
    return meta,table


def action_list(r):
    return [tuple(a) for v in r['blocks'] for a in v['actions']]


def first_difference(a,b):
    for i,(x,y) in enumerate(zip(a,b),1):
        if x!=y:
            return i
    return min(len(a),len(b))+1 if len(a)!=len(b) else 0


def getblock(row,index):
    seq=row['blocks']
    return seq[index] if len(seq)>index and 'end_target' in seq[index] else None


def block_metrics(k,table,names,j):
    """Condition on a measured nonempty endpoint. Use common subsets for pairwise comparisons."""
    items=[table[k][n]['blocks'][j] for n in names]
    base=sum(table['L'][n]['roi_sse'] for n in names)
    base_gt=sum(table['L'][n]['sse'] for n in names)
    total=lambda key:sum(x[key] for x in items)
    return dict(method=k,block=j+1,reached=len(names),start_target_gain=gain(base_gt,total('start_target')),
                end_target_gain=gain(base_gt,total('end_target')),
                incremental_dB=gain(total('start_target'),total('end_target')),
                roi_incremental_dB=gain(total('start_roi'),total('end_roi')),
                initial_error_roi=total('initial_error_roi')/base,
                total_error_roi=total('drift_roi')/base,
                change_error_roi=total('change_error_roi')/base,
                initial_error_gt=total('initial_error_gt')/base_gt,
                total_error_gt=total('drift_gt')/base_gt,
                change_error_gt=total('change_error_gt')/base_gt,
                optimism_roi=(total('end_roi')-total('predicted_roi'))/base,
                error_abs_roi=sum(abs(x['end_roi']-x['predicted_roi']) for x in items)/base,
                target_worse=sum(x['end_target']>x['start_target'] for x in items),
                roi_worse=sum(x['end_roi']>x['start_roi'] for x in items),
                mean_edits=total('kept_at_endpoint')/len(items))


def compare_blocks(method,reference,table,names,j,rng,draws):
    a=block_metrics(method,table,names,j)
    b=block_metrics(reference,table,names,j)
    row=dict(method=method,reference=reference,block=j+1,common=len(names))
    for name in ['change_error_roi','total_error_roi','change_error_gt','total_error_gt',
                 'incremental_dB','end_target_gain','target_worse','roi_worse']:
        row[name+'_new']=a[name]
        row[name+'_ref']=b[name]
    w=rng.multinomial(len(names),np.ones(len(names))/len(names),size=draws)
    get=lambda k,t:np.array([table[k][n]['blocks'][j][t] for n in names])
    interval(row,'target_delta_dB',get(reference,'end_target'),get(method,'end_target'),w)
    for metric in ('change_error_roi','change_error_gt'):
        base='roi_sse' if metric.endswith('roi') else 'sse'
        denom=np.array([table['L'][n][base] for n in names])
        delta=get(method,metric)-get(reference,metric)
        row[metric+'_delta']=delta.sum()/denom.sum()
        row[metric+'_lo'],row[metric+'_hi']=np.percentile((w@delta)/(w@denom),[2.5,97.5])
    return row


def series(table,names,key,field):
    return np.asarray([field(table[key][n]) if callable(field) else table[key][n][field] for n in names],float)


def full_report(table,names,out,*,winner=None,draws=5000):
    out.mkdir(parents=True,exist_ok=True)
    def get(k,field):
        return series(table,names,k,field)
    rng=np.random.default_rng(122809)
    n=len(names)
    p=np.ones(n)/n
    samples=rng.multinomial(n,p,size=draws)
    L=get('L','sse')
    summaries,comparisons,blocks,block_pairs,details,divergence=[],[],[],[],[],[]
    obj_count=sum(len(table['L'][s]['objects']) for s in names)
    pixels=int(get('L','target').sum())
    small=sum(obj['area']<=16 for s in names for obj in table['L'][s]['objects'])
    if n==664:
        assert (obj_count,pixels,small)==(945,28315,368)
    for k,rows in table.items():
        sse=get(k,'sse')
        size=get(k,'size')
        ms=1000*get(k,'seconds')
        # For a predicted-quality rejection the last inspected point never
        # reached packet generation. Only actual byte failures count here.
        before=get(k,lambda x:x['pre_bytes_sse'] if x['reason']=='bytes' else x['sse'])
        summary=dict(method=k,n=n,total_bytes=int(size.sum()),bpp=8*size.sum()/(n*65536),
            calls=int(get(k,'reconstructions').sum()),target_psnr=10*math.log10(255**2*pixels/sse.sum()),
            ms=ms.mean(),median_ms=np.median(ms),p95_ms=np.percentile(ms,95))
        interval(summary,'gain_dB',L,sse,samples)
        interval(summary,'small_dB',get('L',micro),get(k,micro),samples)
        summary.update(roi_dB=gain(get('L','roi_sse').sum(),get(k,'roi_sse').sum()),
             object_dB=gain(get('L',per_object).sum(),get(k,per_object).sum()),
             missed_dB=gain(get('L',missed).sum(),get(k,missed).sum()),
             background_dB=gain(get('L','bg').sum(),get(k,'bg').sum()),
             before_byte_dB=gain(L.sum(),before.sum()),byte_impact_dB=gain(before.sum(),sse.sum()),
             gt_worse=int((sse>L).sum()),gt_better=int((sse<L).sum()),
             quality_rejected=sum(rows[s]['reason']=='predicted_quality' for s in names),
             reverted=sum(rows[s]['reason']=='bytes' for s in names),unchanged=int((get(k,'edits')==0).sum()),
             oversize=int((size>get('L','size')).sum()),planned=get(k,'planned').mean(),edits=get(k,'edits').mean(),
             passes=get(k,'passes').mean(),
             any_stop=sum(any(b['stop'] for b in rows[s].get('blocks',[])) for s in names),
             stop_whole=sum(any(b['edits']==0 for b in rows[s].get('blocks',[])) for s in names),
             earlier=int((get(k,'attempted')<get(k,'planned')).sum()))
        summaries.append(summary)
        for s in names:
            x=rows[s]
            l=table['L'][s]
            details.append(dict(method=k,name=s,target_sse=x['sse'],L_sse=l['sse'],target_dB=gain(l['sse'],x['sse']),
                pre_bytes_sse=x['pre_bytes_sse'] if x['reason']=='bytes' else x['sse'],
                roi_sse=x['roi_sse'],small=micro(x),
                bytes_L=l['size'],bytes=x['size'],trial=x['trial_bytes'],reason=x['reason'],calls=x['reconstructions'],
                planned=x['planned'],attempted=x['attempted'],edits=x['edits'],passes=x['passes'],
                ms=1000*x['seconds'],sha=x['sha']))
        if k=='L':
            continue
        for j in range(4):
            eligible=[s for s in names if getblock(rows[s],j) is not None]
            if eligible:
                blocks.append(block_metrics(k,table,eligible,j))
        refs={'A0':[],'B0':['A0'],'B1':['B0'],'B3':['A0',winner],
              'A1':['A0'],'A2':['A0','A1'],'A3':['A0','A1','A2'],'A4':['A0','A1','A3']}.get(k,['A0'])
        for ref in dict.fromkeys(refs):
            if ref not in table:
                continue
            change=sse-get(ref,'sse')
            joined=dict(method=k,reference=ref,images=n,
                        same_file=sum(rows[s]['sha']==table[ref][s]['sha'] for s in names),
                        better=int((change<0).sum()),worse=int((change>0).sum()),equal=int((change==0).sum()),
                        byte_delta=int(size.sum()-get(ref,'size').sum()),
                        delta_ms=(ms-1000*get(ref,'seconds')).mean(),
                        delta_edits=(get(k,'edits')-get(ref,'edits')).mean())
            interval(joined,'delta_dB',get(ref,'sse'),sse,samples)
            interval(joined,'small_delta_dB',get(ref,micro),get(k,micro),samples)
            interval(joined,'roi_delta_dB',get(ref,'roi_sse'),get(k,'roi_sse'),samples)
            comparisons.append(joined)
            for j in range(4):
                common=[s for s in names if getblock(rows[s],j) is not None
                            and getblock(table[ref][s],j) is not None]
                if common:
                    block_pairs.append(compare_blocks(k,ref,table,common,j,rng,draws))
            by=defaultdict(list)
            for s in names:
                v=rows[s]
                u=table[ref][s]
                x,y=action_list(v),action_list(u)
                step=first_difference(x,y)
                label=('same_trajectory' if not step else 'prefix_only' if step>min(len(x),len(y))
                    else 'first_4' if step<=4 else 'next_4' if step<=8 else 'later')
                by[label].append(s)
            total_abs=np.abs(change).sum()
            for label,part in sorted(by.items()):
                gaps=[rows[s]['sse']-table[ref][s]['sse'] for s in part]
                divergence.append(dict(method=k,reference=ref,category=label,n=len(part),
                   sse_change=sum(gaps),fraction_abs_sse_change=sum(map(abs,gaps))/total_abs if total_abs else 0.,
                   different_files=sum(rows[s]['sha']!=table[ref][s]['sha'] for s in part)))
    for label,values in [('summary',summaries),('comparisons',comparisons),('blocks',blocks),
                         ('block-pairs',block_pairs),('per-image',details),('first-change',divergence)]:
        write(out/(label+'.csv'),values)
    return summaries


def run(folder,suite,out,*,draws=5000):
    selection=load(suite/'selection.json') if (suite/'selection.json').exists() else None
    meta,table=load_table(folder,selection)
    assert load(suite/'jobs.json')==meta['jobs'] and digest(suite/'jobs.json')==meta['manifest']
    code=Path(__file__).resolve().parents[1]
    for name,h in meta['sources'].items():
        assert digest(code/('ops' if name.startswith('eval_') else 'src')/name)==h
    winner=selection['winner'] if selection else None
    names=meta['names']
    original=load(folder/'summary.json')
    s=full_report(table,names,out,winner=winner,draws=draws)
    for row in s:
        k=row['method']
        close(row['gain_dB'],original[k]['gain'])
        close(row['small_dB'],original[k]['small_gain'])
        close(row['target_psnr'],original[k]['target'])
        close(row['ms'],original[k]['mean_ms'])
        assert row['calls']==original[k]['calls'] and row['reverted']==original[k]['byte_fallbacks']
        print(k,'gain',round(row['gain_dB'],6),'small',round(row['small_dB'],5),'worse',row['gt_worse'])
    if len(names)==80:
        reports={}
        for key,data in [('hold',names[:64]),('val',names[64:])]:
            rows=full_report(table,data,out/key,winner=winner,draws=draws)
            reports[key]={r['method']:r['gain_dB'] for r in rows}
        gains={r['method']:r['gain_dB'] for r in s}
        decisions=[]
        for k in [winner,'B3']:
            a=reports['hold'][k]-reports['hold']['A0']
            b=reports['val'][k]-reports['val']['A0']
            c=gains[k]-gains['A0']
            decisions.append(dict(method=k,hold_delta=a,val_delta=b,dev_delta=c,
                                  continue_C=bool(a>0 and b>0 and c>=.05)))
        write(out/'stage-C.csv',decisions)
        print(decisions)
    info=dict(images=len(names),files=len(names)*len(s),draws=draws,
              manifest=meta['manifest'],rows=digest(folder/'rows.json'),above_L=0)
    (out/'verification.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['folder','suite','out']:
        p.add_argument(field,type=Path)
    a=p.parse_args()
    run(a.folder,a.suite,a.out)
