"""Recompute within-archive contrasts of the first generation. No SHA or edit prefix assumed."""
from report import ROOT,read,save_csv,vector,ratio,load
import json,random,hashlib
import numpy as np
s=ROOT/'assets/history'
recovered=ROOT/'assets/recovered'
def interval(a,b,idx):
    return ratio(a.sum(),b.sum()),*np.quantile(ratio(a[idx].sum(-1),b[idx].sum(-1)),[.025,.975])
def run():
    split=read(recovered/'large/split.json')
    pilot=read(recovered/'pilot/split.json')
    ids=read(ROOT/'assets/training_ids.json')
    assert split['train']==ids['fit']+ids['hold'] and split['train'][:64]==pilot['train']
    assert split['val']==pilot['val'] and split['seed']==pilot['seed']==1729
    data=load('E01','test')[0][:32]
    assert not set(p['name'] for p in data)&set(split['train']+split['val'])
    rng=np.random.default_rng(1229);idx=rng.integers(0,32,(10000,32))
    rows=[];table={};bgh=0.
    paths=sorted(s.glob('**/validation.json'))+sorted(s.glob('*/test32.json'))
    for f in paths:
        records=read(f)
        l=[e for e in records if e['method']=='L']
        tag=str(f.parent.relative_to(s))
        for key in ['name','size','target','sse']:
            assert [j[key] for j in l]==[j[key] for j in data]
        bgh=max(bgh,float(np.abs(vector(l,'bg')-vector(data,'bg')).max()))
        for arm in dict.fromkeys(r['method'] for r in records):
            if arm=='L':continue
            rr=[j for j in records if j['method']==arm]
            assert len(rr)==32
            assert all(p['target']==q['target'] and p['name']==q['name'] for p,q in zip(l,rr))
            cap=np.array([q['size']-p['size'] for p,q in zip(l,rr)])
            hit=cap>0
            assert all(r.get('over',flag)==flag for flag,r in zip(hit,rr))
            sent=[x if accepted else y for x,y,accepted in zip(rr,l,~hit)]
            a,b,c=map(vector,(l,rr,sent));dx,lo,hi=interval(a,c,idx)
            k=f'{tag}/{arm}'
            assert k not in table
            table[k]=(b,c)
            rows.append(dict(tag=k,unguarded=ratio(a.sum(),b.sum()),gain=dx,lo=lo,hi=hi,
                             attempts=int((vector(rr,'edits')>0).sum()),actual=int((vector(sent,'edits')>0).sum()),
                             over=int(hit.sum()),one_byte=int((cap==1).sum()),over_help=int((hit&(b<a)).sum()),
                             over_harm=int((hit&(b>a)).sum()),harm=int((c>a).sum()),over_extra=int(cap[hit].sum()),
                             edit_mean=vector(rr,'edits').mean(),sent_edit_mean=vector(sent,'edits').mean()))
    assert len(rows)==76
    print('same L metrics on 32/32, maximum background SSE difference vs E01',bgh)
    for cap in [1,2,4]:
        for phase,other in [('init','seq32'),('rl','steps32')]:
            assert all(np.array_equal(v,w) for v,w in zip(table[f'seq4/{phase}{cap}'],table[f'{other}/{phase}{cap}']))
    pairs=[]
    def diff(arm,control):
        x,y=table[control];a,b=table[arm]
        ung,f,g=interval(x,a,idx);d,l,u=interval(y,b,idx)
        pairs.append(dict(arm=arm,reference=control,raw=ung,raw_lo=f,raw_hi=g,delta=d,lo=l,hi=u,
                          win=int((y>b).sum()),tie=int((y==b).sum()),loss=int((y<b).sum())))
        if arm.endswith(('S16','rl32','rl4')): print(arm,control,'Δ %+.3f [%+.3f,%+.3f]'%(d,l,u))
    for m in ('S1','S4','S16'):
        def q(x):return x+'/'+m
        init=q('large/test32')
        diff(q('large/test32_10'),q('pilot/test32'))
        diff(init,q('large/test32_10'))
        for epoch in range(40,101,10):diff(q('continue100/test32_'+str(epoch)),init)
        for case in ('B','RL'):diff(q('online2/'+case+'/test32'),q('online2/control/test32'))
    for t in ('seq4','seq32'):
        for n in ([1,2,4] if t=='seq4' else [1,2,4,8,16,32]):
            diff(f'{t}/rl{n}',f'{t}/init{n}')
        for m in ('_parallel','_static'):diff(t+'/rl'+m,t+'/init'+m)
    for n in [1,2,4,8,16,32]:
        diff(f'seq32/rl{n}',f'steps32/rl{n}')
    for m in ('rl','init'):
        diff('seq32/'+m+'_static','seq32/'+m+'_parallel')
        diff('seq32/'+m+'32','seq32/'+m+'_static')
    save_csv(ROOT/'early32_limits.csv',rows)
    save_csv(ROOT/'early32_pairs.csv',pairs)
    path=s/'grpo-process-v1/run'
    config=read(path/'config.json');events=[json.loads(j) for j in (path/'training.jsonl').read_text().splitlines()]
    names=split['train'].copy();random.Random(1729).shuffle(names)
    assert [j['name'] for j in events]==names[:len(events)] and all(j['epoch']==1 for j in events)
    assert len(events)<len(names) and config['group']==8
    groups=len(events)
    moves=vector(events,'steps')*config['group']
    assert np.array_equal(moves,np.round(moves)) and moves.max()<=config['group']*32
    summary=dict(num_groups=groups,group=config['group'],planned_groups=len(names)*config['epochs'],
          paths=groups*config['group'],edits=int(moves.sum()),num_nonzero_loss=int(np.count_nonzero(vector(events,'loss'))),
          passes=config['passes'],optim_steps_at_most=groups*config['passes'],hold_overlap=len(set(names[:groups])&set(ids['hold'])),
          positive_rewards=int((vector(events,'reward')>0).sum()),mean_edits=vector(events,'steps').mean(),
          mean_group_reward=vector(events,'reward').mean(),no_evaluation=True,compared_bg_sse_max_abs=bgh)
    (ROOT/'early_incomplete.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':run()
