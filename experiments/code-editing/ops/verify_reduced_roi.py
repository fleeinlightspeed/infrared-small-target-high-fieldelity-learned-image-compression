"""Reproduce counts, true ROI quality and paired results without a global SSE cutoff."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from analyze_reduced import gain,write
from analyze_reduced_coverage import target_coverage
from report_reduced import combine
from verify_reduced_followup import same


def bootstrapped(draws,a,b,f):
    x,y=a.sum(),b.sum()
    lo,hi=np.percentile(f(draws@a,draws@b),[2.5,97.5])
    return f(x,y),lo,hi


def verify(folder,choice,old,out,*,expected=664,draws=5000):
    out.mkdir(exist_ok=True,parents=True)
    meta=json.loads((folder/'config.json').read_text())
    jobs={j['name']:j for j in meta['jobs']}
    names=meta['names']
    assert meta['split']=='test' and meta['fast'] and len(set(names))==len(names)==expected
    assert all(j['mode']=='roi' and 'minimum' not in j and 'skip_below' not in j for j in jobs.values())
    selection=json.loads((choice/'selection.json').read_text())
    extra='pairs' in selection
    sparse=selection.get('design')=='sparse'
    stable=selection.get('design')=='stable'
    series_key='stable' if stable else 'sparse' if sparse else 'match' if extra else 'roi'
    manifest=choice/(series_key+'664_reduced.json')
    pairs={}
    if extra:
        assert selection['run_test'] and selection['pairs']
        pairs={v['candidate']:v['reference'] for v in selection['pairs']}
        assert list(jobs)==[key for cand,ref in pairs.items() for key in [ref,cand]]
        for k,ref in pairs.items():
            assert jobs[k]['policy']==jobs[ref]['policy']
    assert sha256(manifest.read_bytes()).hexdigest()==selection['manifest_sha256']
    assert json.loads(manifest.read_text())==meta['jobs'] and selection['development']==80
    table=combine([folder])
    ref_table=combine([old])
    assert list(table)==['L',*jobs]
    branches={**ref_table,**table} if stable else ref_table if sparse else table
    if stable:
        assert selection['epsilon_units']==16 and all(j['stable_ties'] for j in jobs.values())
        assert set(selection['original'])==set(jobs)
        previous_outputs={**ref_table,**combine([old.parent/'sparse664'])}
    if sparse:
        assert list(jobs)==list(selection['selected'])
        assert all(j['observation']=='adaptive' for j in jobs.values())
    audit=json.loads((folder/'audit.json').read_text())
    summary=json.loads((folder/'summary.json').read_text())
    assert audit['methods']==list(table) and audit['verified']==len(table)*expected
    assert audit['reference_matches']['L']==expected
    assert audit['reference_rows_sha256']==sha256((old/'rows.json').read_bytes()).hexdigest()
    for name in names:
        same(table['L'][name],ref_table['L'][name])
        for key in pairs.values():
            same(table[key][name],ref_table[key][name])
    psnr=lambda a,b:10*np.log10(b/a)
    saved=lambda a,b:100*(1-a/b)
    def series(group,field):
        return np.array([group[n][field] for n in names],float)
    def per_instance(group,small):
        return np.asarray([sum(o['sse']/o['area'] for o in group[n]['objects']
                               if not small or o['area']<=16) for n in names],float)
    def interval(row,label,x,y,fn):
        delta,lo,hi=bootstrapped(samples,x,y,fn)
        row.update({label:delta,label+'_lo95':lo,label+'_hi95':hi})
    rng=np.random.default_rng(1228)
    samples=rng.multinomial(expected,np.ones(expected)/expected,size=draws)
    result,histograms,details,comparisons,switches,old_changes=[],[],[],[],[],[]
    discrepancies=[]
    base=table['L']
    berror=series(base,'sse')
    bsmall=per_instance(base,True)
    pixels=sum(r['target'] for r in base.values())
    if expected==664:
        assert pixels==28315 and len([o for r in base.values() for o in r['objects']])==945
    old_ids={'S24_roi_ref':'S24','R2_roi_ref':'R2','R4_roi_ref':'R4',
             'S24_roi_one':'S24_initial','R2_roi_two':'R2_initial_1',
             'R4_roi_one':'R4_initial','R4_roi_two':'R4_initial_2',
             'R4_roi_three':'R4_initial_13','R4_roi_four':'R4_initial_123'}
    for k,group in table.items():
        job=jobs.get(k,dict(policy='L',observation='baseline'))
        stage=job['observation']
        policy=job['policy']
        reference='L' if k=='L' else policy+'_roi_ref'
        target=series(group,'sse')
        small=per_instance(group,True)
        calls=series(group,'reconstructions')
        ms=1000*series(group,'seconds')
        row=dict(method=k,policy=policy,observation=stage,images=expected,mean_gs=calls.mean(),
                 max_gs=int(calls.max()),total_gs=int(calls.sum()),mean_ms=ms.mean(),
                 median_ms=np.median(ms),p95_ms=np.percentile(ms,95),bytes=int(series(group,'size').sum()))
        row['bpp']=8*row['bytes']/(65536*expected)
        row['target_dB']=10*np.log10(255**2*pixels/target.sum())
        interval(row,'gain_dB',target,berror,psnr)
        interval(row,'small_dB',small,bsmall,psnr)
        row['instance_dB']=psnr(per_instance(group,False).sum(),per_instance(base,False).sum())
        row['detected_dB']=psnr(series(group,'roi_sse').sum(),series(base,'roi_sse').sum())
        row['background_dB']=psnr(series(group,'bg').sum(),series(base,'bg').sum())
        stats=summary[k]
        assert abs(row['target_dB']-stats['target'])<1e-7
        assert abs(row['gain_dB']-stats['gain'])<1e-7
        assert abs(row['small_dB']-(stats['small']-summary['L']['small']))<1e-7
        assert abs(row['mean_ms']-stats['mean_ms'])<1e-7
        assert abs(row['mean_gs']-stats['reconstructions'])<1e-7
        assert row['bytes']==audit['bytes'][k]==stats['bytes'] and stats['oversize']==0
        recorded=Counter()
        if stage=='zero':
            assert not calls.any()
        if k!='L':
            assert 0<=calls.min() and np.floor(calls).tolist()==calls.tolist()
        if stage=='initial':
            assert row['max_gs']<=1+len(job.get('refresh',[]))
        if stage in ('adaptive','delayed'):
            assert row['max_gs']<=1
        if stage=='measured':
            assert row['max_gs']<={'S24':2,'R2':3,'R4':5}[policy]
        assert list(group)==names
        for n,r in group.items():
            b=base[n]
            assert r['target']==b['target'] and r['predicted']==b['predicted']
            assert r['size']<=b['size'] and len(r['sha'])==len(r['luma_sha'])==64
            assert 0<=r['edits']<=r.get('attempted',0)<=r.get('planned',0)<=r.get('decisions',0)<=32
            assert (r['edits']>0)==(r['sha']!=b['sha'])==(r['reason']=='accepted')
            assert sum(o['area'] for o in r['objects'])==r['target']
            assert abs(sum(o['sse'] for o in r['objects'])-r['sse'])<1.e-5
            assert len(b['objects'])==len(r['objects'])
            assert math.isclose(r['roi_sse'],.8*r['core_fp32']+.18*r['halo_fp32']+.02*r['box_fp32'],
                                rel_tol=2e-6,abs_tol=1e-8)
            assert math.isclose(r['pred_sse'],r['core_fp32'],rel_tol=2.e-6,abs_tol=1e-8)
            if k!='L':
                assert r['criterion']=='roi'
                if stage!='adaptive':
                    assert r['observation']==stage
            if r['edits']:
                assert r['trial_bytes']==r['size']
                if r['measured_guard'] or stage=='measured':
                    assert r['roi_sse']<b['roi_sse']
            else:
                assert r['sse']==b['sse'] and r['luma_sha']==b['luma_sha']
            if stage=='delayed':
                assert not r['measured_guard']
                assert bool(r['reconstructions'])==('rebased_after' in r)
                if r['reconstructions']:
                    assert 0<r['rebased_after']<=sum(job['periods'][:job['refresh'][0]])
                    assert math.isfinite(r['rebased_energy']) and r['rebased_energy']>=0
            if stage=='adaptive':
                which=selection['selected'][k]
                src=branches[which['zero']][n]
                pred=src['difficulty']
                assert math.isclose(pred,r['difficulty'],rel_tol=1.e-4,abs_tol=1.e-6)
                option='initial' if pred>=which['cut'] else 'zero'
                assert option==r['branch']==r['observation'] and job['threshold']==which['cut']
                standalone=which[option]
                direct=branches[standalone][n]
                identical=r['sha']==direct['sha']
                if identical:
                    same(r,direct)
                    assert math.isclose(r['roi_sse'],direct['roi_sse'],rel_tol=2.e-6,abs_tol=1.e-8)
                else:
                    # Keep the original, independently encoded files and report the difference.
                    # A separate GPU numerical replay and stable-suite check are mandatory.
                    assert not stable and option=='zero' and r['reconstructions']==direct['reconstructions']==0
                    assert r['planned']==direct['planned'] and r['decisions']==direct['decisions']
                    assert math.isclose(r['predicted_delta'],direct['predicted_delta'],rel_tol=2.e-6,abs_tol=2.e-6)
                    discrepancies.append(dict(name=n,method=k,standalone=standalone,
                        predicted_delta=r['predicted_delta'],direct_delta=direct['predicted_delta'],
                        edits=r['edits'],direct_edits=direct['edits'],bytes=r['size'],direct_bytes=direct['size'],
                        target_sse=r['sse'],direct_target_sse=direct['sse'],roi_sse=r['roi_sse'],
                        direct_roi_sse=direct['roi_sse'],sha256=r['sha'],direct_sha256=direct['sha']))
                switches.append(dict(method=k,name=n,score=r['difficulty'],threshold=which['cut'],
                                     branch=option,standalone=standalone,identical=int(identical),
                                     calls=r['reconstructions'],edits=r['edits'],sha256=r['sha']))
            recorded[r['reason']]+=1
            recorded['gt_worse']+=r['sse']>b['sse']
            recorded['gt_better']+=r['sse']<b['sse']
            recorded['unchanged']+=r['edits']==0
            recorded['roi_worse']+=r['roi_sse']>b['roi_sse']
            recorded['roi_not_better']+=r['edits']>0 and r['roi_sse']>=b['roi_sse']
            recorded['checked_changes']+=r['edits']>0 and r.get('measured_guard',False)
            recorded['zero_calls']+=r['reconstructions']==0
            details.append(dict(method=k,name=n,calls=r['reconstructions'],ms=1000*r['seconds'],
                          edits=r['edits'],reason=r['reason'],bytes=r['size'],L_bytes=b['size'],
                          roi_sse=r['roi_sse'],L_roi_sse=b['roi_sse'],target_sse=r['sse'],
                          L_target_sse=b['sse'],target_gain_dB=gain(b['sse'],r['sse']),
                          branch=r.get('branch',''),rebased_after=r.get('rebased_after',''),
                          measured_guard=r.get('measured_guard',''),sha256=r['sha']))
        assert recorded['gt_worse']==stats['worse']
        row.update(changed=recorded['accepted'],**{i:recorded[i] for i in [
                   'zero_calls','gt_better','gt_worse','unchanged','roi_worse','roi_not_better','checked_changes']})
        row.update(reverted_bytes=recorded['bytes'],edits=series(group,'edits').mean())
        histograms.append(dict(method=k,**{f'calls_{i}':int((calls==i).sum()) for i in range(6)}))
        result.append(row)
        if (stable and k!='L') or (not extra and k in old_ids):
            prior=selection['original'][k] if stable else old_ids[k]
            prev=previous_outputs[prior] if stable else ref_table[prior]
            if stable:
                assert all(r['reconstructions']==prev[n]['reconstructions'] for n,r in group.items())
            old_row=dict(method=k,prior=prior,unchanged_files=sum(group[n]['sha']==prev[n]['sha'] for n in names))
            interval(old_row,'gain_change_dB',target,series(prev,'sse'),psnr)
            old_changes.append(old_row)
        if k=='L':
            continue
        references=[reference] if k!=reference else []
        if k=='R4_roi_three_blocks':
            references.append('R4_roi_three')
        if stage=='adaptive':
            v=selection['selected'][k]
            references.extend([v['zero'],v['initial']])
        if k in ('R4_roi_one','R4_roi_two','R4_roi_three','R4_roi_three_blocks'):
            references.append({'R4_roi_one':'S24_roi_one','R4_roi_two':'R2_roi_two'}.get(k,'R2_roi_ref'))
        if not extra and k==policy+'_roi_one':
            references.append(selection['selected'][policy])
        previous={
            'R2_roi_one':['S24_roi_one'],'R2_roi_two':['R2_roi_one'],
            'R4_roi_one_joint':['R4_roi_one','R4_roi_zero_scaled','R2_roi_one'],
            'R4_roi_two':['R4_roi_one','R4_roi_one_joint'],
            'R4_roi_three':['R4_roi_two'],'R4_roi_three_blocks':['R4_roi_two'],
            'R4_roi_four':['R4_roi_three'],
            'R4_roi_adapt50':['R4_roi_adapt25','S24_roi_one'],
            'R4_roi_adapt25':['S24_roi_adapt50']}
        references.extend(previous.get(k,[]))
        if extra:
            references=[pairs[k]] if k in pairs else []
        for reference in dict.fromkeys(references):
            if reference not in branches:
                continue
            ref=branches[reference]
            comparison=dict(method=k,reference=reference,
                            same_file=sum(group[n]['sha']==ref[n]['sha'] for n in names))
            interval(comparison,'target_delta_dB',target,series(ref,'sse'),psnr)
            interval(comparison,'small_delta_dB',small,per_instance(ref,True),psnr)
            if not sparse and not stable:
                interval(comparison,'ms_saved_pct',ms,1000*series(ref,'seconds'),saved)
            base_calls=series(ref,'reconstructions')
            reduction=(100*(1-calls.sum()/base_calls.sum())) if base_calls.sum()>0 else None
            comparison.update(calls_saved_pct=reduction,gs_difference=calls.mean()-base_calls.mean())
            comparisons.append(comparison)
    for dest,items in [('summary',result),('counts',histograms),('per-image',details),('switches',switches),
                       ('differences',discrepancies),('comparisons',comparisons),('prior',old_changes),('coverage',list(target_coverage(table)))]:
        if items:
            write(out/(dest+'.csv'),items)
    assert len(switches)==(0 if extra else 3*expected)
    if extra:
        assert len(comparisons)==len(pairs)
    if expected==664:
        objects=[o for r in base.values() for o in r['objects']]
        assert sum(o['area']<=16 for o in objects)==368
        assert sum(o['missed'] for o in objects)==18
    record=dict(images=expected,files=len(details),choice=selection['manifest_sha256'],
                rows=sha256((folder/'rows.json').read_bytes()).hexdigest(),bootstrap=draws,
                files_over_limit=0,baseline_matches=expected,adaptive_selections=len(switches),
                adaptive_matches=len(switches)-len(discrepancies),
                differing_images=sorted({r['name'] for r in discrepancies}),
                repeated_control_matches=len(pairs)*expected,
                source=sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'verification.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','choice','prior','out'):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    verify(a.folder,a.choice,a.prior,a.out)
