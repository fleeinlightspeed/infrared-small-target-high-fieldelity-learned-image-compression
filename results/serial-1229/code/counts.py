"""Infer calls only when execution mode is unambiguous. Distinguish padded graph steps."""
from report import ROOT,load,read,save_csv
from collections import Counter
import numpy as np
def counts(p):
    m=read(p)['metrics']
    k=m['arm']
    d=p.parent.parent
    cfg=read(p.parent/'config.json')
    j=cfg['jobs'][0]
    if j['mode']!='roi':return
    spec=next(x for x in cfg['config'] if x['name']==j['policy'])['config']
    custom=read(d/'refresh.json') if (d/'refresh.json').exists() else {}
    periods=j.get('periods')
    if not periods:
        n=custom.get('rounds',spec['rounds'])
        periods=[spec['steps']//n+int(i<spec['steps']%n) for i in range(n)]
    _,r=load(k,m['split'])
    def metric(f):
        z=[f(t) for t in r]
        return round(float(np.mean(z)),4),int(max(z))
    def full(t):
        return t.get('full_calls',int('predictor' in j and t.get('passes',0)>0))
    def delta(t):
        return t.get('delta_calls',t.get('joint_calls',0))
    def policy(t):
        if spec['mode']=='rule':return 0
        passes=t.get('passes',0)
        if spec['mode']=='teacher':return sum(periods[:passes])
        return passes
    result=dict(arm=k,split=m['split'],actor=spec['mode'],schedule=' '.join(map(str,periods)),obs=j['observation'])
    for name,fn in [('estimated_full',full),('delta',delta),('graph_actor_calls',policy),('candidate_refreshes',lambda t:t.get('passes',0)),
           ('decisions',lambda t:t.get('decisions',0)),('kept',lambda t:t['edits']),
           ('modified_trial',lambda t:int(t.get('trial_bytes',0)>0)),('synthesis',lambda t:t['reconstructions'])]:
        result[name],result['max_'+name]=metric(fn)
    if j['observation']=='zero':assert not result['max_synthesis']
    return result
if __name__=='__main__':
    table=[counts(p) for p in sorted((ROOT/'runs').glob('*/*/verified.json'))]
    save_csv(ROOT/'calls.csv',[t for t in table if t])

