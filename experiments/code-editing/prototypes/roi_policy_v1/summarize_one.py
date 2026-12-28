"""Recompute treatment effects using frozen per-image measurements, no model fitting."""
from pathlib import Path
import csv
import json
import argparse
import math
import numpy as np
from symbol_probe import load
from replay_one import observed_measurement


def run(a):
    pairs=json.loads((a.single/'measurements.json').read_text())
    rows=json.loads((a.heads/'rows.json').read_text())
    assert pairs['names']==rows['names']
    scores={k:np.array(v) for k,v in pairs['scores'].items()}
    for k,v in rows['scores'].items():
        if k in scores:assert np.array_equal(scores[k],v)
        scores[k]=np.array(v)
    base=scores['L']
    assert len(base)==64
    uniform=[]
    for i,n in enumerate(rows['names']):
        record=load(a.bank/'bank/train'/Path(n).with_suffix('.pt'))
        assert bool(record['valid'][:72].all())
        assert tuple(base[i])==observed_measurement(record,None)
        for raw in (rows,pairs):
            for k,actions in raw['choices' if raw is rows else 'methods'].items():
                assert tuple(scores[k][i])==observed_measurement(record,actions[i])
        uniform.append(np.array([observed_measurement(record,j) for j in range(72)]).mean(0))
    scores['uniform_expected_sse']=np.stack(uniform)
    rows=[('uniform_expected_sse',['uniform_expected_sse']),('initial',['initial']),
          ('visual',['visual']),('round_global',['round_global']),('round_roi',['round_roi']),
          ('student',['student']),('hard',[k for k in scores if k.startswith('hard')]),
          ('soft',[k for k in scores if k.startswith('soft')]),('G32_first',['G32_first'])]
    draws=np.random.default_rng(1729).integers(len(base),size=(10000,len(base)))
    boot=dict(L=np.zeros(len(draws)))
    summary={}
    for k,keys in rows:
        v=np.stack([scores[j] for j in keys])
        gain=10*np.log10(base[:,0].sum()/v[:,:,0].sum(1))
        bg=10*np.log10(base[:,1].sum()/v[:,:,1].sum(1))
        boot[k]=10*np.log10(base[:,0][draws].sum(1)[None]/v[:,:,0][:,draws].sum(2)).mean(0)
        summary[k]=dict(gain_db=gain.mean(),seeds=gain.tolist(),bg_delta_db=bg.mean(),
                        estimated_bits_change=v[:,:,2].mean(),
                        mean_improved=float((v[:,:,0]<base[None,:,0]).sum(1).mean()),
                        ci95_vs_L=np.percentile(boot[k],[2.5,97.5]).tolist(),
                        ci95_vs_rule=np.percentile(boot[k]-boot['round_roi'],[2.5,97.5]).tolist() if 'round_roi' in boot else None)
    intervals={}
    for f,t in [('soft','hard'),('hard','uniform_expected_sse'),('soft','uniform_expected_sse'),
                ('hard','round_roi'),('soft','round_roi'),('hard','G32_first'),('student','visual')]:
        intervals[f+'_minus_'+t]=dict(gain_db=summary[f]['gain_db']-summary[t]['gain_db'],
                                       ci95=np.percentile(boot[f]-boot[t],[2.5,97.5]).tolist())
    a.out.write_text(json.dumps(dict(images=len(base),replicates=len(draws),summary=summary,
                                     comparisons=intervals),indent=2))
    for name,r in summary.items():
        print(name,round(r['gain_db'],4),np.round(r['ci95_vs_L'],4).tolist(),
              round(r['bg_delta_db'],6),round(r['estimated_bits_change'],3))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('single','heads','bank','out'):
        p.add_argument('--'+x,type=Path,required=True)
    run(p.parse_args())
