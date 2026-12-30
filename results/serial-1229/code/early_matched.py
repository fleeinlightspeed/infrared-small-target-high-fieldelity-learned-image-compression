"""Compare the seed-matched pilot's labels to the first 64 large-run labels."""
from report import ROOT,read,save_csv,load,aligned
from check_legacy import hashfile
import json,sys
def original():
    h=ROOT/'runs/Q01H'
    old=read(h/'loss_old.json')
    new=[json.loads(j)['loss'] for j in (ROOT/'runs/Q01/fit/metrics.jsonl').read_text().splitlines()]
    cfg=read(h/'external.json')
    assert hashfile(ROOT/'assets/recovered/pilot/student.pt')==cfg['files'][cfg['weights']]
    assert len(old)==len(new)==10
    summ=[dict(epoch=i+1,old=a,new=b,delta=b-a) for i,(a,b) in enumerate(zip(old,new))]
    l,x=load('Q01','hold')
    y,z=load('Q01H','hold')
    aligned(l,y,True)
    print('loss gap first/last',summ[0]['delta'],summ[-1]['delta'],'attempted counts match',
          sum(a['attempted']==b['attempted'] for a,b in zip(x,z)))
    save_csv(ROOT/'pilot_match.csv',summ)
def labels():
    import torch
    a,b=[torch.load(ROOT/'runs'/k/'fit/labels.pt',weights_only=True,map_location='cpu') for k in ['Q01','Q02']]
    assert list(a)==list(b)[:64]
    rows=[]
    for key in a:
        s,t=a[key],b[key]
        assert torch.equal(s[0],t[0]) and torch.equal(s[1],t[1])
        rows.append(dict(name=key,labels=s[0].numel(),max_gain_error=float((s[2]-t[2]).abs().max()),
                         max_rate_error=float((s[3]-t[3]).abs().max()),best_gain_match=bool(s[2].argmax()==t[2].argmax())))
    print('initial labels',sum(q['labels'] for q in rows),max(q['max_gain_error'] for q in rows),
          max(q['max_rate_error'] for q in rows),'best',sum(q['best_gain_match'] for q in rows))
    save_csv(ROOT/'pilot_labels.csv',rows)
if __name__=='__main__':(original if sys.argv[1]=='Q01H' else labels)()

