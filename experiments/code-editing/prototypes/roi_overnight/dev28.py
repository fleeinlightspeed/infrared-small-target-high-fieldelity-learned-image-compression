"""Cached FTIC inputs, one fresh early-stop fit for each saved action epoch,
and full 80-image validation with real arithmetic-coded byte counts.

A policy receives only the encoding and detector mask. The synthesis module is
blocked throughout policy inference. Only once a file has been chosen are the
associated integer tensors reconstructed for validation. Real packet round-trip
is additionally checked for both selected and last policies and all test files.
"""
import math
from pathlib import Path
import time
import torch
from torch.nn import functional as F

from shared28 import (BASE, CACHE, CAP, CONFIG, FROZEN_SHA, POINTS, P_SHA, WORK,
                      bind, fix_precision, from_checkpoint, groups, digest, load,
                      read, save, scene_input, split80, stamp, write)
import fit as fit_markov  # import before the codec adds the separate src/fit.py
from fit_endpoints import examples, loss as stop_loss
from halt import PrefixPolicy
from collect_endpoints import visit, select
from base import DEVICE, Model, now, sha
from policy_data import train_images, train_labels, label
from pack import Coder
from search import luma
from policy_metrics import check_frame, score
from search_student import State
from seq_reinforce import estimated_bits
from action_bank import regions

ARCH=dict(kind='aligned',width=24)
POLICY=dict(kind='prefix',base=ARCH)
MASK_PATH=Path('overnight-1227/masks')


def no_synthesis(*args):
    raise RuntimeError('Unexpected image synthesis before choosing a packet')


def db_inputs(names,cache=CACHE,device=DEVICE):
    meta=read(cache/'labels.json')
    images=[]
    for n in names:
        fp=cache/meta[n]['group']/Path(n).with_suffix('.pt')
        assert digest(fp)==meta[n]['cache_sha']
        images.append(load(fp))
    batch={k:torch.stack([r[k] for r in images]).to(device) for k in images[0]}
    assert batch['hyper'].round().equal(batch['hyper'])
    return batch


def rows_to_stats(rows):
    def total(key):
        return sum(r[key] for r in rows)
    def gain(a,b):
        return 10*math.log10(total(a)/total(b))
    n=len(rows)
    assert len({r['name'] for r in rows})==n
    assert all(r['size']<=r['base_bytes'] for r in rows)
    return dict(images=n,base_sse=total('base_sse'),sse=total('sse'),base_bg=total('base_bg'),
                bg=total('bg'),pixels=total('target'),base_bytes=total('base_bytes'),
                bytes=total('size'),delta_bytes=total('size')-total('base_bytes'),
                gain=gain('base_sse','sse'),bg_delta=gain('base_bg','bg'),
                trial_gain=gain('base_sse','trial_sse'),fallback=sum(r['reason']=='bytes' for r in rows),
                no_move=sum(not r['attempted'] for r in rows),mean_attempted=total('attempted')/n,
                mean_edits=total('edits')/n,improved=sum(r['sse']<r['base_sse'] for r in rows),
                worse=sum(r['sse']>r['base_sse'] for r in rows))


class Validator:
    """True validation data. A cached baseline must match historical file SHA."""
    @torch.no_grad()
    def __init__(self,model):
        self.model=model
        self.coder=Coder(model)
        self.names=split80()[1]
        self.data=db_inputs(self.names)
        self.meta=read(CACHE/'labels.json')
        self.masks=train_labels(MASK_PATH)
        self.examples=[]
        self.original=[]
        db=train_images()
        for i,n in enumerate(self.names):
            inp=scene_input(self.data,[i])
            x,c,_=db.read([n])
            assert x.equal(inp.image) and c.bool().equal(inp.roi.bool())
            z=self.data['hyper'][i:i+1]
            packet=self.coder.encode(inp.q,z)
            assert sha(packet)==self.meta[n]['original_sha']
            self.examples.append((inp,z,packet))
            rec=self.model.run(inp.q,z)[0]
            gt=label(self.masks,n)
            r=score(n,'L',x,c,gt,packet,rec,0)
            assert r['size']==self.meta[n]['base_size']
            self.original.append(r)
        stamp('VALIDATION_READY',len(self.names),sum(r['size'] for r in self.original))

    @torch.no_grad()
    def evaluate(self,policy,cap=CAP,check=False,out=None,tag='validation'):
        policy.eval()
        if out is not None:
            out.mkdir(exist_ok=True,parents=True)
        rows=[]
        start=now()
        for n,(inp,z,packet),orig in zip(self.names,self.examples,self.original):
            hook=self.model.net.g_s.register_forward_pre_hook(no_synthesis)
            try:
                q,moves=policy.rollout(inp,cap)
                steps=[[int(m.index),int(m.delta)] for m in moves if int(m.delta)]
                assert len({i for i,d in steps})==len(steps)==int(q.ne(inp.q).sum())<=cap
                trial=self.coder.encode(q,z) if steps else packet
                failed=len(trial)>len(packet)
                sent=packet if failed else trial
            finally:
                hook.remove()
            # No access to annotations or reconstructed validation images by policy.
            gt=label(self.masks,n)
            if steps:
                rec=check_frame(self.coder,trial,q,z) if check else self.model.run(q,z)[0]
                row=score(n,tag,inp.image,inp.roi,gt,trial,rec,len(steps))
            else:
                row=orig
            selected=orig if failed else row
            if check and (failed or not steps):
                unmodified=check_frame(self.coder,packet,inp.q,z)
                assert sha(luma(unmodified)[0].contiguous().cpu().numpy().tobytes())==orig['luma_sha']
            if out is not None:
                f=out/(Path(n).stem+'.flx')
                if f.exists():
                    assert f.read_bytes()==sent
                else:
                    f.with_suffix('.tmp').write_bytes(sent)
                    f.with_suffix('.tmp').replace(f)
            rows.append(dict(name=n,tag=tag,cap=cap,base_sse=orig['sse'],base_bg=orig['bg'],
                             base_bytes=orig['size'],base_sha=orig['sha'],target=orig['target'],
                             sha=selected['sha'],size=selected['size'],sse=selected['sse'],bg=selected['bg'],
                             luma_sha=selected['luma_sha'],trial_sse=row['sse'],trial_bg=row['bg'],
                             trial_bytes=len(trial),trial_sha=sha(trial),attempted=len(steps),
                             edits=0 if failed else len(steps),action_list=steps,
                             reason='bytes' if failed else 'accepted' if steps else 'stop'))
        stats=rows_to_stats(rows)
        return dict(tag=tag,cap=cap,rows=rows,stats=stats,seconds=now()-start,roundtrip=check)


class StopTraining:
    """Generate fresh G32-style endpoint preferences on the current student's path."""
    @torch.no_grad()
    def __init__(self,model,names,data=None):
        assert names==split80()[0]
        self.model,self.names=model,names
        data=db_inputs(names) if data is None else data
        self.data=data
        db=train_images()
        boxes=[]
        for j in range(0,len(names),32):
            x,c,b=db.read(names[j:j+32])
            sl=slice(j,j+len(x))
            assert x.equal(data['image'][sl].float()/255) and c.bool().equal(data['roi'][sl])
            boxes.append(b)
        self.box=torch.cat(boxes)
        # Hyper-parameters are independent of the current integers.
        z=data['hyper']+model.med
        self.h=torch.cat([torch.cat([model.net.h_mean_s(v),model.net.h_scale_s(v)],1)
                          for v in z.split(16)])
        stamp('STOP_CACHE',len(names))

    @torch.no_grad()
    def collect(self,actor,batch=24,limit=None):
        n=len(self.names) if limit is None else limit
        assert 1<=n<=len(self.names)
        net=self.model.net
        actor=actor.eval()
        parts=[]
        for j in range(0,n,batch):
            s=slice(j,min(n,j+batch))
            inp=scene_input(self.data,s)
            x,c=inp.image,inp.roi
            state=State(inp.y,inp.q,inp.mu,inp.sigma,x,c,self.box[s])
            f,moves,length,snaps=visit(actor,inp,POINTS)
            roi=regions(state)
            y=luma(x)
            err,rate=[],[]
            for q in snaps.unbind(1):
                mu,sd,corr=net.tca(self.h[s],q)
                rec=net.g_s(q+.5*corr.tanh()).clamp(0,1)
                se=(luma(rec)-y).square()
                err.append((roi*se[:,None]).sum((2,3)))
                rate.append(estimated_bits(net,state._replace(q=q,mu=mu,sigma=sd)))
            parts.append(dict(input=f,moves=moves,length=length,
                              errors=torch.stack(err,1),bits=torch.stack(rate,1)))
        allrows={k:torch.cat([p[k] for p in parts]).cpu() for k in parts[0]}
        allrows['names']=self.names[:n]
        allrows['target']=torch.tensor([select(int(t),POINTS,e,b) for t,e,b in zip(
            allrows['length'],allrows['errors'],allrows['bits'])])
        assert allrows['input'].isfinite().all()
        return allrows


def clone_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def train_stop(actor,records,epochs=60,seed=1729):
    """Always use epoch 60 of the STOP fit. Only action epoch varies for selection."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        policy=PrefixPolicy(ARCH)
        policy.base.load_state_dict(clone_state(actor))
        head=policy.head
        x,y,w=examples(records)
        if not bool((w>0).any()):
            # A base actor stopping immediately cannot be extended by the auxiliary head.
            head.center.zero_()
            head.scale.fill_(1.)
        else:
            head.center.copy_(x[w>0].mean(0))
            head.scale.copy_(x[w>0].std(0,unbiased=bool((w>0).sum()>1)).clamp_min(.01))
        opt=torch.optim.AdamW(head.parameters(),lr=.006,weight_decay=.005)
        history=[clone_state(head)]
        losses=[]
        for epoch in range(epochs):
            for ids in torch.randperm(len(x)).split(64):
                opt.zero_grad(set_to_none=True)
                obj=stop_loss(head(x[ids]),y[ids],w[ids])
                obj.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                losses.append(float(stop_loss(head(x),y,w)))
            history.append(clone_state(head))
    return policy.eval().requires_grad_(False),dict(seed=seed,loss=losses,heads=history)


def pilot():
    fix_precision()
    t=now()
    model=Model('L')
    assert digest(BASE/'stop/chosen.pt')==P_SHA
    policy=from_checkpoint(BASE/'stop/chosen.pt',DEVICE)
    val=Validator(model)
    stamp('VALIDATOR',now()-t)
    result=val.evaluate(policy,tag='P')
    check={r['name']:r for sub in ('valP_out','holdRound_out')
           for r in read(BASE/sub/'rows.json') if r['method']=='P_32'}
    assert set(check)==set(val.names)
    for row in result['rows']:
        for k in ('sse','size','sha','action_list','trial_sse','bg','trial_sha'):
            assert row[k]==check[row['name']][k],(row['name'],k,row[k],check[row['name']][k])
    stamp('P_MATCH',result['stats'],result['seconds'])
    write(WORK/'val_P.json',result)
    cache=StopTraining(model,split80()[0])
    t=now()
    r=cache.collect(policy.base)
    stamp('ENDPOINTS',now()-t,'mean',float(r['target'].float().mean()),
          'peak',int(torch.cuda.max_memory_allocated()/2**20))
    prev=load(BASE/'endpoints/fit.pt')
    diff=tuple(int((r[k]!=prev[k]).sum()) for k in ('target','length','moves'))
    stamp('ENDPOINT_DIFFERENCE batch24 vs batch8',diff)
    t=now()
    student,hist=train_stop(policy.base,r)
    stamp('STOP_TRAINED',now()-t,hist['loss'][-1],len(hist['heads']))
    write(WORK/'pilot.json',dict(P=result['stats'],compare=diff,stop=hist['loss'][-1]))
    stamp('PILOT_DONE')


if __name__=='__main__':
    pilot()
