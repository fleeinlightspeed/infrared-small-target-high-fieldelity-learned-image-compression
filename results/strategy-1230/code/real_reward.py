"""Re-score sampled edits with the *joint* frozen TCA + synthesis. No actor inputs here."""
import json
from pathlib import Path
import numpy as np
import torch
from contexts import ROOT,BANK,load_names,synth,energies
from base import Model
from train_direct import digest
from edit_world import begin,advance
from response_train import terminal_cost, advantages

def comparison(a,b,valid):
    # Exclude numerical ties symmetrically. Return counts, not means of percentages.
    ok=valid & (a.abs()>1.e-6) & (b.abs()>1.e-6)
    return torch.stack([valid.sum(),ok.sum(),((a*b<0)&ok).sum(),
                        ((a-b).abs()*valid).sum().double(),
                        (a*valid).sum().double(),(b*valid).sum().double()])

class RealReward:
    """Identical edit sets of the same training image have identical quantized latents."""
    @torch.no_grad()
    def __init__(self,bank_data,device='cuda',chunk=16):
        assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
        self.net=Model('L').net
        assert not self.net.training and not any(p.requires_grad for p in self.net.parameters())
        doc=json.loads((ROOT/'contexts.json').read_text())
        names=load_names()
        assert [r['name'] for r in doc['files']]==names and doc['bank']==digest(BANK/'hashes.json')
        self.chunk=chunk
        self.device=device
        self.ids=bank_data['ids']
        self.valid=bank_data['valid']
        self.delta=bank_data['delta']
        assert self.ids.shape==(583,144)
        self.memo=[{} for _ in names]
        self.onehot=np.packbits(np.concatenate([np.zeros((1,144),np.uint8),np.eye(144,dtype=np.uint8)]),axis=1)
        self.data={}
        for i,r in enumerate(doc['files']):
            file=ROOT/'states'/(Path(r['name']).stem+'.pt')
            assert digest(file)==r['hash']
            obj=torch.load(file,map_location='cpu',weights_only=True)
            for key,v in obj.items():
                if i==0:
                    self.data[key]=torch.empty((len(names),*v.shape[1:]),device=device,dtype=v.dtype)
                self.data[key][i].copy_(v[0])
        print('reward states verified',len(names),flush=True)

    @torch.no_grad()
    def measure(self,items):
        if not items: return np.empty((0,5),np.float32)
        row=torch.as_tensor([a[0] for a in items],device=self.device)
        bits=np.frombuffer(b''.join(a[1] for a in items),dtype=np.uint8).reshape(-1,18)
        selected=torch.as_tensor(np.unpackbits(bits,axis=1),device=self.device,dtype=torch.bool)
        assert not (selected & ~self.valid[row]).any()
        output=[]
        for ii,sel in zip(row.split(self.chunk),selected.split(self.chunk)):
            length=len(ii)
            if length < self.chunk:
                ii=torch.cat([ii,ii[-1:].expand(self.chunk-length)])
                sel=torch.cat([sel,sel[-1:].expand(self.chunk-length,-1)])
            q=self.data['q'][ii]
            q.flatten(1).scatter_add_(1,self.ids[ii],self.delta[ii]*sel)
            y=synth(self.net,self.data['h'][ii],q)
            output.append(energies(y,self.data['x'][ii],self.data['masks'][ii])[:length])
        scores=torch.cat(output).cpu().numpy()
        assert scores.shape==(len(items),5) and np.isfinite(scores).all()
        return scores

    @torch.no_grad()
    def score(self,batch,indices,gt,real,reward,direct,check=False):
        choice=batch.choice.cpu().numpy()
        move=choice!=0
        T,B,G=choice.shape
        assert np.all((~move[:-1])<=~move[1:]) and direct in (64,128)
        # Map the sampled subbank back to the 144-column bank. Bits 128..143 are saving.
        labels=np.where(choice>direct,choice+128-direct,choice)
        codes=np.bitwise_or.accumulate(self.onehot[labels],axis=0)
        assert np.array_equal(np.unpackbits(codes,axis=-1).sum(-1),move.cumsum(0))
        scores=np.zeros((T,B,G,5),dtype=np.float32)
        missing={}
        indices=list(map(int,indices))
        for t,i,g in zip(*np.nonzero(move)):
            source=indices[i]
            key=codes[t,i,g].tobytes()
            value=self.memo[source].get(key)
            if value is None:
                missing.setdefault((source,key),[]).append((t,i,g))
            else:
                scores[t,i,g]=np.frombuffer(value,np.float32)
        items=list(missing)
        measured=self.measure(items)
        for (idx,key),value in zip(items,measured):
            self.memo[idx][key]=value.tobytes()
            for t,i,g in missing[(idx,key)]:
                scores[t,i,g]=value
        results=torch.from_numpy(scores).to(self.device)
        # Check against independent scalar, time-ordered application of the chosen edits.
        tests=[]
        if check and move.any():
            for t in sorted(set([0,min(7,T-1),int(np.nonzero(move)[0].max())])):
                if not move[t].any(): continue
                b,g=np.argwhere(move[t])[0]
                i=indices[b]
                q=self.data['q'][i:i+1].clone()
                for edit in choice[:t+1,b,g]:
                    assert edit
                    q.flatten()[real.ids[b,edit-1]]+=real.delta[b,edit-1]
                err=energies(synth(self.net,self.data['h'][i:i+1],q),
                             self.data['x'][i:i+1],self.data['masks'][i:i+1])[0]
                cur=results[t,b,g]
                torch.testing.assert_close(err,cur,atol=.006,rtol=.001)
                tests.append(dict(step=t+1,image=i,trajectory=int(g),
                              max_relative=float(((err-cur).abs()/(1+err)).max())))
        hidden=begin(real,G)
        e=gt.initial[:,None].expand(-1,G,-1)
        prev=torch.zeros_like(hidden.spent)
        count=torch.zeros_like(prev)
        rewards=[]
        for ch,v in zip(batch.choice,results):
            active=ch.ne(0)
            # Preserve rate and admissibility semantics exactly. Throw away the cached error.
            prior=hidden.error
            hidden=advance(real,hidden,ch)
            hidden=hidden._replace(error=torch.where(active[...,None],v[...,:4],prior))
            e=torch.where(active[...,None],v[...,4:],e)
            count=count+active
            score,risk=reward.potential(real,hidden,gt,e,count)
            rewards.append((score-prev)*active)
            prev=score
        actual=terminal_cost(torch.stack(rewards),batch.choice,risk)
        assert torch.isfinite(actual).all() and (actual[batch.choice.eq(0)]==0).all()
        torch.testing.assert_close(actual.sum(0),prev-risk*(count>0),rtol=2e-4,atol=5e-5)
        new=batch._replace(rewards=actual)
        a0,a1=advantages(batch,.9),advantages(new,.9)
        assert torch.isfinite(a1).all()
        edit=batch.choice.ne(0)
        info=dict(active=int(move.sum()),unique_new=len(items),padded=(-len(items))%self.chunk,
                  scalar_checks=tests,reward=comparison(batch.rewards,actual,edit).tolist(),
                  advantage=comparison(a0,a1,batch.valid).tolist(),
                  adv_edit=comparison(a0,a1,edit).tolist(),adv_stop=comparison(a0,a1,batch.valid&~edit).tolist())
        depth={}
        for j in (1,2,4,8,16,24,32):
            if j>T:break
            z=j-1
            depth[str(j)]=dict(r=comparison(batch.rewards[z],actual[z],edit[z]).tolist(),
                               a=comparison(a0[z],a1[z],batch.valid[z]).tolist())
        info['by_depth']=depth
        return new,info
