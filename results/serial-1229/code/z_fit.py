"""Replay a single fixed-state Z training condition on its original CPU runtime."""
from pathlib import Path
import hashlib,json,time,argparse
from datetime import datetime,timezone
import torch
from torch.nn import functional as F
from report import ROOT,read
import z_pilot_eval as pilot
import z_align_eval as align
import z_dense_fit as dense
import z_hard_fit as hard
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def run(a):
    old=ROOT.parent/'z-pilot/result'
    values=ROOT.parent/'z-align/values'
    d=ROOT/'zfits'/a.kind
    d.mkdir(exist_ok=False,parents=True)
    start=datetime.now(timezone.utc).isoformat()
    t=time.monotonic()
    dense.setup()
    (x,valid,labels,gains),refs=dense.verified_data(ROOT.parent)
    if a.kind=='pilot':
        mapped=[pilot.mapped(r) for i in range(16) for r in load(old/'raw'/f'{i:02d}.pt')['rows'] if pilot.mapped(r)>=0]
        labels=torch.tensor(mapped)
    assert len(labels)==223 and valid.all()
    training_names=sorted({load(old/'raw'/f'{i:02d}.pt')['name'] for i in range(16)})
    assert len(training_names)==16 and set(training_names)<=set(read(ROOT/'assets/training_ids.json')['fit'])
    torch.manual_seed(pilot.SEED)
    model=pilot.ResponseActor()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    order=hashlib.sha256();history=[];updates=0
    for ep in range(pilot.EPOCHS):
        ids=torch.randperm(len(labels));order.update(ids.numpy().tobytes())
        total=0.
        for b in ids.split(32):
            logits=model(x[b],valid[b])
            if a.kind in ('pilot','align'):
                loss=F.cross_entropy(logits,labels[b])
            elif a.kind=='dense':
                ce,aux=dense.objectives(logits,valid[b],labels[b],gains[b])
                loss=ce+aux
            else:
                ce,aux,_,_=hard.objectives(logits,valid[b],labels[b],gains[b])
                loss=ce+aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=float(loss.detach())*len(b)
            updates+=1
        history.append(total/len(labels))
    assert updates==280
    model.eval()
    torch.save(model.state_dict(),d/'student.pt')
    original=(old if a.kind=='pilot' else ROOT.parent/('z-'+a.kind))/'fit/student.pt'
    teacher_weights=load(original)
    same=all(torch.equal(v,teacher_weights[k]) for k,v in model.state_dict().items())
    fixed=[]
    with torch.no_grad():
        for i in range(16,24):
            im=load(old/'raw'/f'{i:02d}.pt')
            for step,r in enumerate(im['rows']):
                choice=int(model(r['x'][None],r['valid'][None])[0].argmax())
                gain=float(r['last']-r['truth'][choice-1,0].double()) if choice else 0.
                fixed.append(dict(name=im['name'],step=step+1,choice=choice,gain=gain))
    late=[r for r in fixed if r['step']>8]
    assert len(fixed)==128 and len(late)==64
    cfg=dict(kind=a.kind,seed=pilot.SEED,epochs=pilot.EPOCHS,updates=updates,train=training_names,
             labels=len(labels),no_op=int((labels==0).sum()),batches=order.hexdigest(),
             sha=sha(d/'student.pt'),original_sha=sha(original),tensor_match=same,
             fixed_avg=sum(r['gain'] for r in fixed)/128,late_avg=sum(r['gain'] for r in late)/64,
             late_harmful=sum(r['gain']<-1.e-4 for r in late),seconds=time.monotonic()-t,
             start=start,end=datetime.now(timezone.utc).isoformat())
    for name,content in [('fit',cfg),('loss',history),('fixed',fixed)]:
        (d/(name+'.json')).write_text(json.dumps(content,indent=1,allow_nan=False))
    print(a.kind,'identical',same,sha(original)==sha(d/'student.pt'),'order',order.hexdigest()[:8],
          'held',round(cfg['fixed_avg'],4),'late',round(cfg['late_avg'],4),cfg['late_harmful'])
    assert same and order.hexdigest()=='6f15c05d53c109655dc99c450708177ca569430613ff4c6cf180b005738479c2'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['pilot','align','dense','hard'])
    run(p.parse_args())

