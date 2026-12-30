"""Reconstruct image batches and replacement decisions using counts only."""
import hashlib,random,json
from collections import Counter
from report import ROOT,read,save_csv
from check_legacy import hashfile
def fit(k):
    p=ROOT/'runs'/k/'fit'
    c=read(p/'config.json');a=c['args']
    raw=ROOT/'assets/roi'
    l=read(raw/'counts.json')
    v=read(raw/'visit_counts.json')
    src=raw/'historical/roi-markov-1227/g32-v1/code/prototypes/roi_markov'
    assert c['source']['states.py']==hashfile(src/'states.py')
    assert c['source']['fit.py']==hashfile(src/'fit.py')
    assert c['labels']==l['labels'] and c['offline']==sum(l['lengths'].values())==10844
    names=c['train_names'];assert len(names)==563 and set(names)==set(l['lengths'])
    groups=[j.rsplit('/',1)[-1] for j in a['visited']]
    assert [l[s]['metadata']for s in groups]==c['rounds']
    assert all(set(v[s])==set(names) and sum(v[s].values())==l[s]['counts']['states']-l[s]['counts']['origins'] for s in groups)
    assert c['student_states']==sum(sum(v[s].values()) for s in groups)
    rng=random.Random(a['seed'])
    logs=[];sequence=hashlib.sha256()
    for epoch in range(a['epochs']):
        chunks=[]
        # states.batches consumes two floats per entry, even without any visits.
        for i,name in enumerate(names):
            n=l['lengths'][name];rows=list(range(n));rng.shuffle(rows)
            replace=[]
            choices=[s for s in groups for _ in range(v[s][name])]
            for j in rows:
                u,w=rng.random(),rng.random()
                replace.append(choices[int(w*len(choices))] if choices and u<a['ratio'] else 'teacher')
            for j in range(0,n,a['share']):chunks.append((i,rows[j:j+a['share']],replace[j:j+a['share']]))
        rng.shuffle(chunks)
        count=Counter()
        for j in range(0,len(chunks),a['batch']):
            block=chunks[j:j+a['batch']]
            sequence.update(json.dumps([(names[i],order) for i,order,_ in block]).encode())
            for i,order,which in block:count.update(which)
        assert sum(count.values())==c['offline']
        logs.append(dict(arm=k,epoch=epoch+1,batches=(len(chunks)+a['batch']-1)//a['batch'],
            slots=sum(count.values()),teacher=count['teacher'],r0=count['r0'],r1=count['r1'],hash=sequence.hexdigest()))
    return logs,dict(arm=k,selected=read(p/'chosen.json')['epoch'],epochs=a['epochs'],batch=a['batch'],share=a['share'],lr=a['lr'],
          updates=sum(z['batches'] for z in logs),n=sum(z['slots'] for z in logs),
          n0=sum(z['r0'] for z in logs),n1=sum(z['r1'] for z in logs),input_states=c['student_states'],
          init=hashfile(p/'epoch_000.pt'),sampler=sequence.hexdigest(),params=c['params'])
def run():
    rows=[];samples=[]
    for matched in [('R15','R16'),('R19','R20','R21','R22'),('R23','R24')]:
        pair=[]
        for k in matched:
            if not (ROOT/'runs'/k/'roi_check.json').exists():continue
            steps,r=fit(k);pair.append(r);samples+=steps;rows.append(r)
            print(k,r['updates'],r['n'],r['n0'],r['n1'],'share',round((r['n0']+r['n1'])/r['n'],5))
        for key in ['updates','sampler','params','init','lr']:assert len({r[key] for r in pair})<=1,(key,matched)
    if len(rows)==8:assert len({r['sampler']for r in rows[2:]})==1
    save_csv(ROOT/'roi_sampling.csv',rows);save_csv(ROOT/'roi_sampling_epochs.csv',samples)
if __name__=='__main__':run()
