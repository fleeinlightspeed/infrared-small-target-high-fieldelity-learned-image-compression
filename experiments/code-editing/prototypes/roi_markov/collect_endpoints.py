"""Training only. Distil G32 checkpoint selection on frozen student rollouts.

No label masks. No candidate substitution. Once all actions have been chosen,
score the visited prefixes on detector regions using the actual frozen FTIC-L.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import torch

from markov import HERE,from_checkpoint,unpack
from halt import features
from labels import groups,digest,FROZEN_SHA
from targets import scene_input
sys.path.insert(0,str(HERE.parents[1]/'src'))
from base import DEVICE,Model
from policy_data import train_images
from response_codec import choose_checkpoint
from edit_world import weighted
from seq_reinforce import estimated_bits
from search import luma
from search_student import State
from action_bank import regions


@torch.no_grad()
def visit(policy,inp,points):
    sc=policy.prepare(inp)
    q=sc.q0
    active=sc.local.any(1)
    snapshots=[q]
    feats=[]; paths=[]
    for t in range(32):
        pred,embedding=policy.predict_state(sc,q,32)
        feats.append(features(sc,q,32,pred,embedding))
        value,j=pred.logits.flatten(1).max(1)
        active=active & pred.stop.lt(0) & value.isfinite()
        idx,sign=unpack(j)
        sign=sign*active
        paths.append(torch.stack((idx.masked_fill(~active,-1),sign),1))
        q=q.flatten(1).scatter_add(1,idx[:,None],sign[:,None].to(q)).view_as(q)
        if t+1 in points:
            snapshots.append(q)
    assert len(snapshots)==len(points)
    n=q.ne(sc.q0).sum((1,2,3))
    path=torch.stack(paths,1)
    assert torch.equal(n,path[:,:,1].ne(0).sum(1))
    return torch.stack(feats,1),path,n,torch.stack(snapshots,1)


def select(length,points,errors,bits):
    # G32 prefers a safe endpoint, then the lowest weighted distortion. The
    # post-selection quality guard sends an unchanged image if none improved.
    stages=[]
    prev=0
    for j,t in enumerate(points[1:],1):
        k=min(t,length)
        if k==prev:
            continue
        prev=k
        stages.append((j,errors[j],bits[j]-bits[0],k))
    if not stages:
        return 0
    _,energy,_,step=choose_checkpoint(stages,errors[0],3.)
    if energy[3] > errors[0,3]*1.01 or weighted(energy)>=weighted(errors[0]):
        return 0
    return step


@torch.no_grad()
def collect(model,db,policy,cache,labels,names,group,points):
    items=[]
    for name in names:
        path=cache/group/Path(name).with_suffix('.pt')
        assert labels[name]['group']==group and digest(path)==labels[name]['cache_sha']
        items.append(torch.load(path,map_location='cpu',weights_only=True))
    raw={k:torch.stack([i[k] for i in items]).to(DEVICE) for k in items[0]}
    inp=scene_input(raw,torch.arange(len(names),device=DEVICE))
    x,core,box=db.read(names)
    assert torch.equal(x,inp.image) and torch.equal(core.bool(),inp.roi)
    feat,moves,n,snaps=visit(policy,inp,points)
    # The entire action sequence is fixed before any true image is synthesized.
    net=model.net
    z=raw['hyper']+model.med
    h=torch.cat([net.h_mean_s(z),net.h_scale_s(z)],1)
    state=State(inp.y,inp.q,inp.mu,inp.sigma,x,core,box)
    roi=regions(state)
    base=luma(x)
    errors=[];bits=[]
    for q in snaps.unbind(1):
        mu,sd,corr=net.tca(h,q)
        rec=net.g_s(q+.5*corr.tanh()).clamp(0,1)
        err=(luma(rec)-base).square()
        errors.append((roi*err[:,None]).sum((2,3)))
        bits.append(estimated_bits(net,state._replace(q=q,mu=mu,sigma=sd)))
    errors=torch.stack(errors,1).cpu()
    bits=torch.stack(bits,1).cpu()
    target=torch.tensor([select(int(k),points,e,b) for k,e,b in zip(n.cpu(),errors,bits)])
    assert (target<=n.cpu()).all() and feat.isfinite().all() and errors.isfinite().all()
    return dict(names=names,input=feat.cpu(),moves=moves.cpu(),length=n.cpu(),target=target,
                errors=errors,bits=bits)


@torch.no_grad()
def run(a):
    assert digest(a.config)==FROZEN_SHA
    model,db=Model('L'),train_images()
    policy=from_checkpoint(a.student,DEVICE)
    labels=json.loads((a.cache/'labels.json').read_text())
    split=groups()
    points=[0,1,2,4,8,12,16,20,24,28,32]
    meta=dict(code=digest(__file__),student=digest(a.student),config=FROZEN_SHA,
              labels=digest(a.cache/'labels.json'),points=points,batch=a.batch,
              features=digest(HERE/'halt.py'),align=digest(HERE/'aligned.py'))
    a.out.mkdir(exist_ok=True,parents=True)
    manifest=a.out/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==meta
    else:
        manifest.write_text(json.dumps(meta,indent=2))
    print('START',meta,flush=True)
    start=time.monotonic()
    summary={}
    for g in ('val','fit'):
        names=[n for n in split[g] if labels[n]['moves']]
        assert set(names).isdisjoint(split['hold'])
        blocks=[]
        for i in range(0,len(names),a.batch):
            files=names[i:i+a.batch]
            block=a.out/(g+'_%04d.pt'%i)
            if not block.exists():
                data=collect(model,db,policy,a.cache,labels,files,g,points)
                torch.save(data,block.with_suffix('.part'))
                block.with_suffix('.part').replace(block)
            item=torch.load(block,weights_only=True,map_location='cpu')
            assert item['names']==files
            blocks.append(item)
            if not i or len(blocks)%8==0 or i+a.batch>=len(names):
                print(g,min(len(names),i+a.batch),len(names),round(time.monotonic()-start,1),
                      'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        merged={k:torch.cat([b[k] for b in blocks]) for k in blocks[0] if k!='names'}
        merged['names']=names
        torch.save(merged,a.out/(g+'.pt'))
        target=merged['target']
        summary[g]=dict(images=len(names),no_move=int((target==0).sum()),
                        mean=float(target.float().mean()),max=int(target.max()),
                        mean_raw=float(merged['length'].float().mean()),
                        sha=digest(a.out/(g+'.pt')))
        print(g,summary[g],flush=True)
    (a.out/'complete.json').write_text(json.dumps(summary,indent=2))
    print('DONE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','config','student','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--batch',type=int,default=8)
    run(p.parse_args())
