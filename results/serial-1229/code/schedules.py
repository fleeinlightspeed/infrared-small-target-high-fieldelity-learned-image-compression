"""Audit all schedule variants against identical deployable weights and image order."""
from report import ROOT,read,load,aligned,save_csv
import sys,numpy as np,json
def study(ids):
    reference=None
    table=[]
    for k in ids:
        d=ROOT/'runs'/k
        cfg=read(d/'hold/config.json')
        j=cfg['jobs'][0]
        x=next(z for z in cfg['config'] if z['name']==j['policy'])
        actual={s:x[s+'_sha256'] for s in ('weights','templates','world_weights')}
        actual['residual']=j['sha256']
        if reference is None: reference=actual
        else:assert actual==reference
        spec=x['config']
        assert spec['mode']=='dynamic' and j['observation']=='zero' and j['stable_ties']
        periods=j.get('periods',[spec['steps']//spec['rounds']]*spec['rounds'])
        _,r=load(k,'hold')
        if k==ids[0]: base=r
        else:aligned(base,r)
        m=read(d/'hold/verified.json')['metrics']
        assert all(0<=a['edits']<=a['planned']<=a['decisions']<=sum(periods) and a['passes']<=len(periods) for a in r)
        assert all(a['reconstructions']==0 and a.get('joint_calls',0)<=a['passes'] for a in r)
        assert j.get('refiner_sha256') in (None,read(ROOT/'runs/E00/hold/config.json')['jobs'][0]['refiner_sha256'])
        s=dict(arm=k,schedule='+'.join(map(str,periods)),delta='refiner' in j,
               gain=m['gain'],ms=m['ms'],blocks=m['blocks'],decisions=m['choices'],
               proposals=np.mean([a['planned'] for a in r]),edits=m['edits'],
               max_steps=sum(periods),all_blocks=sum(a['passes']==len(periods) for a in r),
               fewer_moves=sum(a['planned']<sum(periods) for a in r),
               full_edits=sum(a['edits']==sum(periods) for a in r),
               calls=m['calls'],reverted=m['L_equal'],worse=m['worse'])
        table.append(s)
        print(k,s['schedule'],'Delta',s['delta'],'{gain:+.4f} planned {proposals:.2f} kept {edits:.2f} full edits {full_edits}'.format(**s))
    save_csv(ROOT/'schedules.csv',table)
    (ROOT/'schedule_weights.json').write_text(json.dumps(reference,indent=1))
if __name__=='__main__':study(sys.argv[1:])
