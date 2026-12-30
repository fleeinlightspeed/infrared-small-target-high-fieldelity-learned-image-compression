"""Sensitivity of epoch choices on development images; fixed-policy objective decomposition."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_block_grpo import close,load,write
from choose_block_grpo import PRIORITY
from report_block_grpo import gain,interval,load_table,micro


def leave_out(root,runs,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    by={}
    names=None
    original=None
    for run in runs:
        history=load(root/run/'history.json')
        assert len(history)>1
        by[run]=[]
        for i,s in enumerate(history):
            r=load(root/run/f'hold-{i:02d}.json')
            if names is None:
                names=[p['name'] for p in r]
                original=np.array([p['L_sse'] for p in r])
            assert [p['name'] for p in r]==names and len(names)==64
            close(original,[p['L_sse'] for p in r])
            err=np.array([p['sse'] for p in r])
            close(gain(original.sum(),err.sum()),s['validation']['gain'])
            by[run].append(err)
        by[run]=np.stack(by[run])

    choice=[]
    sets=[(k,[k]) for k in runs]
    if set(runs)>=set(PRIORITY):
        sets.append(('A_family',list(PRIORITY)))
    for family,labels in sets:
        for zero in [False,True]:
            order=([(labels[0],0)] if zero else [])
            order.extend((k,i) for k in labels for i in range(1,len(by[k])))
            for k in labels:
                close(by[k][0],by[labels[0]][0])
            scores=np.stack([by[k][i] for k,i in order])
            total=scores.sum(axis=1)
            # Tie order is fixed by PRIORITY and earliest epoch. Min SSE maximizes gain.
            best=total.argmin()
            index=(total[:,None]-scores).argmin(axis=0)
            ref=by[labels[0]][0]
            assigned=scores[index,np.arange(len(names))]
            pick=order[best]
            counts=Counter(order[j] for j in index)
            alt=(ref.sum()-ref)/(total[best]-scores[best])
            gaps=10*np.log10(alt)
            rows.append(dict(family=family,allow_epoch_zero=zero,run=pick[0],epoch=pick[1],
                same_choice=int((index==best).sum()),total=len(names),unique_choices=len(counts),
                all_dB=gain(original.sum(),total[best]),loo_dB=gain(original.sum(),assigned.sum()),
                all_change_dB=gain(ref.sum(),total[best]),loo_change_dB=gain(ref.sum(),assigned.sum()),
                fixed_change_min_dB=gaps.min(),fixed_change_max_dB=gaps.max(),
                votes=' '.join(f'{k}-{i}={v}' for (k,i),v in counts.most_common())))
            for k,n in enumerate(names):
                which=order[index[k]]
                choice.append(dict(family=family,allow_epoch_zero=zero,held_out=n,
                              chosen=which[0],epoch=which[1],sse=assigned[k],
                              baseline_sse=ref[k],L_sse=original[k],fixed_change_dB=gaps[k]))
    write(out/'selection-robustness.csv',rows)
    write(out/'selection-by-image.csv',choice)
    for r in rows:
        if not r['allow_epoch_zero']:
            print(r['family'],r['run'],r['epoch'],r['same_choice'],'of 64 same pick,',
                  round(r['all_change_dB'],5),'full vs',round(r['loo_change_dB'],5),'leave-one-out')
    return rows


def quality(l,r):
    gt=(l['sse']-r['sse'])/(l['sse']+1)
    roi=(l['roi_sse']-r['roi_sse'])/(l['roi_sse']+1)
    return .7*gt+.3*roi,gt,roi


def small_sse(r):
    return sum(v['sse'] for v in r['objects'] if v['area']<=16)


def decompose(table,names,out,winner=None):
    rows=[]
    out.mkdir(parents=True,exist_ok=True)
    base=[table['L'][n] for n in names]
    initial=np.array([r['sse'] for r in base])
    k=len(names)
    rng=np.random.default_rng(122867)
    w=rng.multinomial(k,np.ones(k)/k,5000)
    # Sorting uses L alone. No policy outcome, GT or rank is used by an encoder.
    ranks=np.argsort(-initial,kind='stable')
    head=ranks[:int(np.ceil(k*.1))]
    tail=ranks[len(head):]
    for key in table:
        if key=='L':
            continue
        targets=['B0'] if key=='B1' else ['A0']
        if key=='B3' and winner:
            targets.append(winner)
        if key=='A0':
            targets=['L']
        for ref in targets:
            new=[table[key][n] for n in names]
            old=[table[ref][n] for n in names]
            def get(data,f):
                return np.asarray([f(r) for r in data])
            before=get(old,lambda r:r['sse'])
            after=get(new,lambda r:r['sse'])
            diff=before-after
            prev=np.array([quality(l,r) for l,r in zip(base,old)])
            full=np.array([quality(l,r) for l,r in zip(base,new)])
            tiny_before=get(old,small_sse)
            tiny_after=get(new,small_sse)
            tiny=tiny_before-tiny_after
            denom=before.sum()
            rest=(diff.sum()-tiny.sum())/denom
            record=dict(method=key,reference=ref,n=k,Q=full[:,0].mean(),Q_ref=prev[:,0].mean(),
                 gt_normalized=full[:,1].mean(),roi_normalized=full[:,2].mean(),
                 delta_gt_normalized=(full[:,1]-prev[:,1]).mean(),
                 delta_roi_normalized=(full[:,2]-prev[:,2]).mean(),
                 Q_improvements=int((full[:,0]>prev[:,0]).sum()),
                 Q_declines=int((full[:,0]<prev[:,0]).sum()),
                 gt_fraction_saved=diff.sum()/denom,
                 small_fraction_saved=tiny.sum()/denom,larger_fraction_saved=rest,
                 small_equal_delta_dB=gain(get(old,micro).sum(),get(new,micro).sum()),
                 small_pixel_delta_dB=gain(tiny_before.sum(),tiny_after.sum()),
                 larger_pixel_delta_dB=gain(denom-tiny_before.sum(),after.sum()-tiny_after.sum()),
                 top10_images=len(head),top10_share_L=initial[head].sum()/initial.sum(),
                 top10_fraction_saved=diff[head].sum()/denom,
                 rest_fraction_saved=diff[tail].sum()/denom,
                 drop_one_low_dB=(10*np.log10((denom-before)/(after.sum()-after))).min(),
                 drop_one_high_dB=(10*np.log10((denom-before)/(after.sum()-after))).max())
            interval(record,'delta_dB',before,after,w)
            interval(record,'delta_Q',prev[:,0]/k,full[:,0]/k,w,log=False)
            close(record['delta_Q'],record['Q']-record['Q_ref'])
            close(record['gt_fraction_saved'],record['small_fraction_saved']+rest)
            close(record['gt_fraction_saved'],record['top10_fraction_saved']+record['rest_fraction_saved'])
            rows.append(record)
    write(out/'objectives.csv',rows)
    return rows


def fixed(folder,suite,out):
    selection=load(suite/'selection.json') if (suite/'selection.json').is_file() else None
    meta,table=load_table(folder,selection)
    winner=selection['winner'] if selection else None
    names=meta['names']
    a=decompose(table,names,out,winner)
    if len(names)==80:
        decompose(table,names[:64],out/'hold',winner)
        decompose(table,names[64:],out/'val',winner)
    for item in a:
        print(item['method'],'vs',item['reference'],'Q delta',round(item['delta_Q'],5),
              'dB',round(item['delta_dB'],5))
    return a


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    q=p.add_subparsers(dest='action',required=True)
    s=q.add_parser('loo')
    s.add_argument('root',type=Path)
    s.add_argument('out',type=Path)
    s.add_argument('arms',nargs='+')
    s=q.add_parser('fixed')
    s.add_argument('folder',type=Path)
    s.add_argument('suite',type=Path)
    s.add_argument('out',type=Path)
    a=p.parse_args()
    if a.action=='loo':
        leave_out(a.root,a.arms,a.out)
    else:
        fixed(a.folder,a.suite,a.out)
