"""Assess historical S24 training increments within observation conditions."""
from report import ROOT,read,save_csv,load,aligned,compare
from factors import contrast
import sys
def check():
    real=['Y01','Y02','Y03','Y04','Y05','Y06','O15']
    pred=['Y07','Y08','Y09','Y10','Y11','Y12','I05']
    old=['Y13',None,None,'Y14','Y15','Y16','O16']
    names=['rule','teacher BC18','teacher GRPO14','project','distill11','log2','linear7']
    rows=[];effects=[]
    for q,x in enumerate(zip(real,pred,old)):
        h=None
        row=dict(stage=names[q])
        for k,mode in zip(x,['initial','zero','measured']):
            if not k: continue
            d=ROOT/'runs'/k
            if not (d/'hold/verified.json').exists():continue
            m=read(d/'hold/verified.json')['metrics']
            t=read(d/'condition.json')
            assert t['policy']=='S24' and t['observation']==mode and not t['periods']
            job=read(d/'suite.json')[0]
            assert 'refiner' not in job
            cfg=next(y for y in read(d/'manifest.json') if y['name']=='S24')
            if h:assert h==cfg
            else:h=cfg
            row[mode]=m['gain'];row[mode+'_arm']=k
        if len(row)>1:rows.append(row)
    for a,b in [(1,0),(2,1),(3,0),(4,3),(5,4),(6,4),(6,5),(6,0)]:
        q,r,g,t=real[a],real[b],pred[a],pred[b]
        if not all((ROOT/'runs'/s/'hold/verified.json').exists() for s in (q,r,g,t)):continue
        w=contrast({q:1,r:-1,g:-1,t:1})
        i=compare(load(r,'hold')[1],load(q,'hold')[1])
        j=compare(load(t,'hold')[1],load(g,'hold')[1])
        effects.append(dict(stage=names[a],base=names[b],known=i['delta'],estimated=j['delta'],**w))
        print(names[a],'-',names[b],'known %.3f est %.3f'%(i['delta'],j['delta']),
              'interaction {value:+.3f} [{lo:+.3f},{hi:+.3f}]'.format(**w))
    if len(rows)==7 and all(len(x)>=5 for x in rows):
        save_csv(ROOT/'stage_observation.csv',[{k:r.get(k) for k in rows[0]} for r in rows])
    save_csv(ROOT/'stage_interactions.csv',effects)
if __name__=='__main__':check()
