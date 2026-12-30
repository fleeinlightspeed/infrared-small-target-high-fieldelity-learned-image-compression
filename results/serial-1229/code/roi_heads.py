"""Check frozen ROI actions. Recalculate original stopping labels with / without a full-image gate."""
from report import ROOT,save_csv,load,read,compare
import torch,sys,json
from check_legacy import hashfile

def target(length,steps,error,bits,guard):
    xs=[];prev=0
    for i,j in enumerate(steps[1:],1):
        k=min(j,length)
        if k==prev: continue
        prev=k;xs.append((i,k))
    if not xs:return 0
    indices=[i for i,j in xs]
    spent=bits[indices]-bits[0]
    score=.8*error[:,0]+.18*error[:,1]+.02*error[:,2]
    good=score[indices]<score[0]
    if guard:good&=error[indices,3]<=error[0,3]*1.01
    if not good.any():return 0
    safe=good & (spent<=-3.)
    mask=safe if safe.any() else good
    return xs[int(score[indices].masked_fill(~mask,torch.inf).argmin())][1]
def tensor(p):return torch.load(p,map_location='cpu',weights_only=True)
def one(arm,base):
    home=ROOT/'runs'/arm;policy=ROOT/'runs'/base/'fit/chosen.pt'
    a=read(home/'fit/config.json')
    assert a['base']==hashfile(policy)==read(home/'manifest.json')['student']
    assert a['manifest']==hashfile(home/'manifest.json')
    old=tensor(policy)['weights'];new=tensor(home/'fit/chosen.pt')['weights']
    assert all(torch.equal(t,new['base.'+k]) for k,t in old.items())
    steps=read(home/'manifest.json')['points']
    entries=[]
    for g in ('fit','val'):
        source=ROOT/('roi_ep_'+arm)/(g+'.pt')
        assert hashfile(source)==read(home/'complete.json')[g]['sha']
        raw=tensor(source);n=len(raw['names'])
        assert raw['names']==a['train_names' if g=='fit' else 'val_names']
        assert n==(563 if g=='fit' else 16)
        t0=[];t1=[]
        for idx,name in enumerate(raw['names']):
            args=(int(raw['length'][idx]),steps,raw['errors'][idx],raw['bits'][idx])
            before=target(*args,True);after=target(*args,False)
            assert before==int(raw['target'][idx])
            t0.append(before);t1.append(after)
        e=dict(arm=arm,base=base,group=g,n=n,states=len(steps)*n,changed=sum(a!=b for a,b in zip(t0,t1)),
          with_gate_stop0=t0.count(0),without_gate_stop0=t1.count(0),
          with_gate_mean=sum(t0)/n,without_gate_mean=sum(t1)/n,trainable=a['trainable'],frozen_tensors=len(old))
        entries.append(e)
        print(arm,g,'labels',n,'changed without gate',e['changed'],'means %.2f %.2f'%(e['with_gate_mean'],e['without_gate_mean']),'stop0',e['with_gate_stop0'],e['without_gate_stop0'])
    _,x=load(base,'hold');_,y=load(arm,'hold')
    assert all(r['attempted']<=s['attempted'] for r,s in zip(y,x))
    print('trainable',a['trainable'],'base tensors verified',len(old),'fewer steps',sum(r['attempted']<s['attempted'] for r,s in zip(y,x)))
    return entries
if __name__=='__main__':
    rows=[]
    for k,b in [('R31','R19'),('R32','R22')]:
        if (ROOT/'runs'/k/'roi_check.json').exists():rows+=one(k,b)
    save_csv(ROOT/'roi_head_labels.csv',rows)
