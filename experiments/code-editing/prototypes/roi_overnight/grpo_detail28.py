"""Descriptive diagnostics on logged training rollouts only.

Depth comparisons condition on survival. These are not control experiments,
nor an estimate of the quality of the greedy policy on validation/test data.
"""
from collections import defaultdict,Counter
from pathlib import Path
import argparse
import numpy as np
import torch
from shared28 import load,read
from measure_fraction import write_csv


def summarize(root,out):
    out.mkdir(exist_ok=True,parents=True)
    report=[]
    levels=[]
    for config in sorted((root/'grpo').glob('*/config.json')):
        folder=config.parent
        cfg=read(config)
        group=cfg['options']['group']
        totals=Counter()
        stats=defaultdict(Counter)
        bins=[(0,4),(4,8),(8,16),(16,24),(24,32)]
        for trace in sorted(folder.glob('trace_*.pt')):
            x=load(trace)
            for rec in x['audits']:
                choice=rec['actions'].long()
                t,m=choice.shape
                images=m//group
                totals.update(images=images,paths=m,edits=int((choice>=0).sum()),decisions=int(rec['valid'].sum()))
                for key in ('policy_time','synthesis_time','packet_time','gradient_time','unique_states'):
                    totals[key]+=rec['stats'][key]
                for j in range(0,m,group):
                    paths={tuple(int(d) for d in row if d>=0) for row in choice[:,j:j+group].T.tolist()}
                    totals['distinct_paths']+=len(paths)
                    totals['distinct_first']+=len({p[0] if p else -1 for p in paths})
                    totals['distinct_states']+=len({tuple(sorted(p)) for p in paths})
                    totals['zero_variance']+=int(rec['total'][j:j+group].std(unbiased=False)<1.e-6)
                    totals['equal_first']+=int(len({p[0] if p else -1 for p in paths})==1)
                errors=rec['metrics'].double()
                change=errors[:-1]-errors[1:]
                z=rec['advantage'].double()
                lp=rec['old_logp'].double()
                reward=rec['reward'].double()
                for low,high in bins:
                    if low>=t:
                        continue
                    ix=slice(low,min(high,t))
                    move=choice[ix]>=0
                    stop=rec['valid'][ix]&~move
                    d=stats[(low,high)]
                    r=reward[ix][move]
                    gains=change[ix][move]
                    a=z[ix][move]
                    d.update(moves=len(r),stop=int(stop.sum()),
                        favorable_stop=int((z[ix][stop]>0).sum()),
                        beneficial=int((gains[:,0]>0).sum()),neutral=int((gains[:,0]==0).sum()),
                        reward_positive=int((r>0).sum()),
                        opposite=int(((gains[:,0]*r)<0).sum()),
                        reward=float(r.sum()),gt=float(gains[:,0].sum()),
                        bits=-float(gains[:,3].sum()),
                        step_adv=float(a.sum()),absolute_adv=float(a.abs().sum()),
                        favorable=int((a>0).sum()),old_nll=-float(lp[ix][move].sum()))
        if not totals['images']:
            continue
        report.append(dict(trial=folder.name,images=totals['images'],group=group,
            paths=totals['paths'],steps=totals['edits'],decisions=totals['decisions'],
            distinct_first_per_group=totals['distinct_first']/totals['images'],
            single_first_fraction=totals['equal_first']/totals['images'],
            distinct_sequences_per_group=totals['distinct_paths']/totals['images'],
            distinct_final_per_group=totals['distinct_states']/totals['images'],
            identical_return_fraction=totals['zero_variance']/totals['images'],
            synthesized=totals['unique_states'],policy_s=totals['policy_time'],
            synthesis_s=totals['synthesis_time'],coding_s=totals['packet_time'],
            optimizer_s=totals['gradient_time']))
        for (a,b),d in sorted(stats.items()):
            n=d['moves']
            if not n:
                continue
            levels.append(dict(trial=folder.name,first=a+1,last=b,moves=n,stop=d['stop'],
                stop_adv_positive=d['favorable_stop'],beneficial=d['beneficial'],neutral=d['neutral'],
                harmful=n-d['beneficial']-d['neutral'],reward_positive=d['reward_positive'],
                reward_opposite_to_quality=d['opposite'],mean_reward=d['reward']/n,
                mean_gt_sse_decrease=d['gt']/n,mean_est_bits_increase=d['bits']/n,
                mean_advantage=d['step_adv']/n,mean_absolute_advantage=d['absolute_adv']/n,
                positive_advantage=d['favorable'],mean_joint_nll=d['old_nll']/n))
    assert report and levels
    write_csv(out/'grpo_exploration.csv',report)
    write_csv(out/'grpo_by_depth.csv',levels)
    return report,levels


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('evidence',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    print(summarize(a.evidence,a.output)[0])
