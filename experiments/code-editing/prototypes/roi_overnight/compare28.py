"""Compare frozen choices without treating repeated use of the images as new samples."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from shared28 import read,write
from measure_fraction import values,resampling,interval,gain,write_csv

DECISIONS=('best','last','stable')


def columns(name,ref,current):
    select=(np.asarray(ref)>0)&(np.asarray(current)>0)
    assert np.isfinite(ref).all() and np.isfinite(current).all()
    lo,hi=interval(ref,current)
    return {name:gain(ref,current),name+'_lo':lo,name+'_hi':hi,
            name+'_wins':int(np.sum(current<ref)),name+'_losses':int(np.sum(current>ref)),
            name+'_ties':int(np.sum(current==ref)),name+'_positive_pairs':int(select.sum())}


def selection_summary(d):
    selection=read(d/'selection.json')
    rows=[read(d/'epochs'/f'epoch_{e:03d}.json')['rows'] for e in range(1,31)]
    x=values(rows[0],'base_sse')
    y=np.asarray([values(v,'sse') for v in rows])
    assert y.shape==(30,80)
    gains=10*np.log10(x.sum()/y.sum(1))
    e=selection['best']-1
    assert gains.argmax()==e
    # Stability under omission of each validation image, without retraining.
    loo=(y.sum(1,keepdims=True)-y).argmin(axis=0)
    # This is a diagnostic within a round. Earlier collectors were picked
    # using all 80 validation images, so this is not cross-fitted evaluation.
    rng=np.random.default_rng(20261228)
    heldout=np.zeros(80)
    folds=[]
    for ids in np.array_split(rng.permutation(80),5):
        pick=int((y.sum(1)-y[:,ids].sum(1)).argmin())
        heldout[ids]=y[pick,ids]
        folds.append(pick+1)
    return dict(group=d.name,best=selection['best'],stable=selection['stable'],last=selection['last'],
                best_val_db=float(gains[e]),stable_val_db=float(gains[selection['stable']-1]),
                last_val_db=float(gains[-1]),best16=int(y[:,:16].sum(1).argmin()+1),
                best64=int(y[:,16:].sum(1).argmin()+1),omit_one_kept=int((loo==e).sum()),
                fold_epochs=' '.join(map(str,folds)),heldout_diagnostic_db=gain(x,heldout),
                val_range_db=float(gains.max()-gains.min()),
                last10_sd_db=float(gains[-10:].std(ddof=1)))


def matched_averages(tables,tags):
    # Same images, resampled in pairs across all policies and rounds. The
    # empirical spread across seeds/rounds has not been added to this CI.
    if not tables:
        return []
    rows=[]
    for a,b in [('best','last'),('stable','last'),('best','stable')]:
        comparisons=[]
        point=[]
        weights=resampling(664)
        for tag in tags:
            r=tables[tag]
            delta=10*np.log10((weights@r[b])/(weights@r[a]))
            comparisons.append(delta)
            point.append(gain(r[b],r[a]))
        avg=np.mean(comparisons,axis=0)
        lo,hi=np.quantile(avg,[.025,.975])
        rows.append(dict(contrast=a+'-'+b,groups=' '.join(tags),
                         average_db=float(np.mean(point)),lo=float(lo),hi=float(hi),
                         wins=sum(v>1.e-10 for v in point),losses=sum(v< -1.e-10 for v in point),
                         ties=sum(abs(v)<=1.e-10 for v in point)))
    return rows


def compare(root,groups,output):
    output.mkdir(exist_ok=True,parents=True)
    table={}; rows=[]; summary=[]; recorded=[]
    names=None
    for tag in groups:
        d=root/tag
        row=selection_summary(d)
        summary.append(row)
        test=read(d/'test/rows.json')
        ref=[r for r in test if r['method']=='L']
        assert len(ref)==664
        if names is None:
            names=[r['name'] for r in ref]
        assert names==[r['name'] for r in ref]
        choices={}
        detail=dict(group=tag)
        for k in DECISIONS:
            item=[r for r in test if r['method']==k.title()+'_32']
            assert [r['name'] for r in item]==names
            choices[k]=values(item,'sse')
            detail[k+'_epoch']=row[k]
            detail[k+'_val']=row[k+'_val_db']
            detail[k+'_test']=gain(values(ref,'sse'),choices[k])
            detail[k+'_bytes']=int(sum(r['size'] for r in item)-sum(r['size'] for r in ref))
        table[tag]=choices
        for a,b in [('best','last'),('stable','last'),('best','stable')]:
            detail.update(columns(a+'_vs_'+b,choices[b],choices[a]))
        rows.append(detail)
        with (d/'audit_test.csv').open() as handle:
            recorded.extend(csv.DictReader(handle))
    write_csv(output/'selection.csv',summary)
    write_csv(output/'by_round.csv',rows)
    write_csv(output/'all_test.csv',recorded)
    averages=matched_averages(table,groups)
    write_csv(output/'selection_pairs.csv',averages)
    write(output/'selection_summary.json',dict(protocol='pooled target PSNR of final files',
          per_round=rows,paired_mean=averages,stability=summary))
    return rows,averages


def late_effects(folder,file,output):
    rec=read(folder/file)
    content=rec['records']
    assert len(content)==80
    own=[]; common=[]
    for tag in rec['sha']:
        base=values([u['own'][tag]['at']['0'] for u in content],'sse')
        for t in rec['grid']:
            y=values([u['own'][tag]['at'][str(t)] for u in content],'sse')
            own.append(dict(model=tag,cap=rec['cap'],edits=t,
                            would_reach=sum(u['own'][tag]['stop']>=t for u in content),
                            **columns('gain_db',base,y)))
        for k in rec['starts']:
            before=values([u['own']['P']['at'][str(k)] for u in content],'sse')
            old=values([u['common'][str(k)]['P']['end'] for u in content],'sse')
            after=values([u['common'][str(k)][tag]['end'] for u in content],'sse')
            common.append(dict(model=tag,prefix=k,edits=rec['horizon'],
                               would_stop_now=sum(u['common'][str(k)][tag]['stop']==0 for u in content),
                               **columns('increment_db',before,after),**columns('vs_P_db',old,after)))
    output.mkdir(exist_ok=True,parents=True)
    write_csv(output/'forced_lengths.csv',own)
    write_csv(output/'same_start.csv',common)
    return own,common


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('evidence',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('groups',nargs='+')
    p.add_argument('--diagnostic')
    a=p.parse_args()
    compare(a.evidence,a.groups,a.output)
    if a.diagnostic:
        late_effects(a.evidence,a.diagnostic,a.output)
