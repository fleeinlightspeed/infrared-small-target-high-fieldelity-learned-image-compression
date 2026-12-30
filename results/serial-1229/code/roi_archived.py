"""Historical ROI action prefixes, real file records, trial lengths and byte fallback."""
from pathlib import Path
from report import ROOT,read,load,aligned,vector,save_csv,compare,ratio
from check_legacy import hashfile
import numpy as np,sys
home=ROOT.parent/'strategy-review-1228/evidence/roi-markov-1227/g32-v1'
out=ROOT/'roi_archive'
files={'state':'holdState_out','round':'holdRound_out','offline':'holdAP_out'}
keys={'state':['C','S','A','D','M','H'],'round':['R','G','P'],'offline':['AP']}
def load_one(mode):
    f=home/files[mode]/'rows.json'; rows=read(f)
    table={k:[r for r in rows if r['method']==k] for k in {q['method'] for q in rows}}
    assert set(table)=={'L',*(f'{k}_{t}' for k in keys[mode] for t in (1,4,8,16,32))}
    base=table['L'];aligned(load('E00','hold')[0],base,True)
    return table
def raw(q):return [dict(row,sse=row['trial_sse'],sha=row['trial_sha'],size=row['trial_bytes']) for row in q]
def audit(mode):
    out.mkdir(exist_ok=True)
    tab=load_one(mode);base=tab['L']
    events=[];trials=[];pairs=[]
    sha=hashfile(home/files[mode]/'rows.json')
    for k in keys[mode]:
        for t in (1,4,8,16,32):
            m=f'{k}_{t}';rows=tab[m]
            aligned(base,rows)
            for a,b in zip(base,rows):
                assert b['size']<=a['size'] and b['attempted']==len(b['action_list'])<=t
                if b['trial_bytes']>a['size']:
                    assert b['reason']=='bytes' and b['sha']==a['sha'] and b['sse']==a['sse']
                else:
                    assert b['reason'] in ['stop','accepted']
                    assert b['sha']==b['trial_sha'] and b['sse']==b['trial_sse']
                trials.append(dict(mode=mode,method=m,name=b['name'],limit=t,
                  requested=b['attempted'],accepted=b['edits'],before=b['trial_sse'],after=b['sse'],
                  max_bytes=a['size'],trial_bytes=b['trial_bytes'],reason=b['reason'],harm=b['sse']-a['sse']))
            s=compare(base,rows)
            events.append(dict(mode=mode,tag=k,steps=t,arm=m,
                unguarded=float(ratio(vector(base).sum(),vector(rows,'trial_sse').sum())),
                bypass=sum(r['reason']=='bytes' for r in rows),stops=sum(r['reason']=='stop' for r in rows),
                attempted=vector(rows,'attempted').mean(),edits=vector(rows,'edits').mean(),digest=sha,**s))
            if t==32:print(m,'gain {delta:+.4f} [{lo:+.4f},{hi:+.4f}] unguarded {unguarded:+.4f} over {bypass}'.format(**events[-1]))
    aux={'state':[('S','C'),('A','C'),('D','A'),('M','A'),('D','M'),('H','M')],
         'round':[('R','M'),('G','H'),('G','R'),('P','R')],
         'offline':[('AP','A'),('P','AP')]}
    if mode!='state':tab.update(load_one('state'))
    if mode=='offline':tab.update(load_one('round'))
    for k,r in aux[mode]:
        prefix=k in ['AP','P'] and r in ['A','R']
        for t in (1,4,8,16,32):
            a,b=tab[k+'_'+str(t)],tab[r+'_'+str(t)]
            shorter=None;count=None
            if prefix:
                assert all(e['action_list']==f['action_list'][:e['attempted']] for e,f in zip(a,b))
                shorter=sum(e['attempted']<f['attempted'] for e,f in zip(a,b))
                count=vector(b,'attempted').mean()-vector(a,'attempted').mean()
            u=compare(b,a);p=compare(raw(b),raw(a))
            pairs.append(dict(arm=k,reference=r,steps=t,shorter=shorter,mean_removed=count,
                trial_delta=p['delta'],trial_lo=p['lo'],trial_hi=p['hi'],**u))
            if t==32:print(k,r,'{delta:+.4f} [{lo:+.4f},{hi:+.4f}] shorter {shorter} before cap {trial_delta:+.3f}'.format(**pairs[-1]))
    for name,data in [('metrics',events),('trials',trials),('pairs',pairs)]:save_csv(out/(mode+'_'+name+'.csv'),data)
if __name__=='__main__':audit(sys.argv[1])

