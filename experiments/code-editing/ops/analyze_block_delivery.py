"""Cost of validation and counterfactual removal of final byte fallback, no new training."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from analyze_block_credit import alternatives
from audit_block_grpo import close,load,write


def measure(folder):
    meta=load(folder/'config.json')
    history=load(folder/'history.json')
    mode=meta['arm']
    total=Counter()
    for ep in history[1:]:
        t=ep['epoch_seconds']
        total['all_seconds']+=t
        total['train_seconds']+=ep['train_seconds']
        with (folder/f"groups-{ep['epoch']:02d}.jsonl").open() as f:
            for line in f:
                r=json.loads(line)
                total['groups']+=1
                total['suffixes']+=len(r['reason'])
                total['trials']+=r['trials']
                total['unique_trials']+=r['trials_distinct']
                rejected=r['reason'].count('bytes')
                if not rejected:
                    continue
                total['groups_with_fallback']+=1
                total['byte_fallbacks']+=rejected
                # Keep the entire path, checkpoint, stopping and pre-delivery
                # decision fixed. Remove only the final byte correction.
                final=np.asarray(r['returned'])
                raw=np.asarray(r['pre_delivery'])
                n=len(final)
                indices=np.arange(n)
                last=np.array(r['reached'],bool).sum(axis=0)-1
                payments=np.array(r['rewards'])
                payments[last,indices]+=raw-final
                changed=dict(r,rewards=payments,returned=raw)
                before=alternatives(r)[1][mode]
                close(before,r['advantages'],2.e-8)
                after=alternatives(changed)[1][mode]
                assert (np.asarray(r['bytes_trial'])>r['bytes_L']).sum()==rejected
                if np.max(np.abs(before-after))>1.e-6:
                    total['groups_changed']+=1
                if not ((before>=before.max()-1.e-6)&(after>=after.max()-1.e-6)).any():
                    total['disjoint_best']+=1
                total['flips']+=np.count_nonzero((before*after<0)&(abs(before)>1e-6)&(abs(after)>1e-6))
                total['delta_reward']+=sum(raw-final)
                total['abs_adv_difference']+=sum(abs(before-after))
    n=total['suffixes']
    seconds=total['all_seconds']-total['train_seconds']
    def seconds_per(r):
        return r['epoch_seconds']-r['train_seconds']
    avg=np.mean([seconds_per(x) for x in history[1:]])
    return dict(name=meta['run'],mode=mode,epochs=len(history)-1,validation_0=history[0]['epoch_seconds'],
        train_s=total['train_seconds'],train_plus_validation_s=total['all_seconds'],
        validation_s=seconds,validation_s_per_epoch=avg,validation_share=seconds/total['all_seconds'],
        groups=total['groups'],suffixes=n,trials=total['trials'],distinct_trials=total['unique_trials'],
        byte_fallbacks=total['byte_fallbacks'],groups_with_fallback=total['groups_with_fallback'],
        groups_adv_changed=total['groups_changed'],groups_top_disjoint=total['disjoint_best'],
        adv_sign_flips=total['flips'],mean_Q_change=total['delta_reward']/n,
        mean_abs_adv_change=total['abs_adv_difference']/n)


def analyze(root,arms,out):
    out.mkdir(exist_ok=True,parents=True)
    rows=[measure(root/k) for k in arms]
    write(out/'delivery.csv',rows)
    for r in rows:
        print(r['name'],'validation',round(r['validation_share']*100,2),'%','groups with fallback',
              r['groups_with_fallback'],'adv changed',r['groups_adv_changed'],'sign flips',r['adv_sign_flips'])
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('arms',nargs='+')
    a=p.parse_args()
    analyze(a.root,a.arms,a.out)
