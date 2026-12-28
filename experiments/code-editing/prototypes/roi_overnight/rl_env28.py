"""Exact training-time FTIC synthesis for every visited integer edit state."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from shared28 import (BASE,CACHE,read,scene_input,split80,stamp)
from dev28 import (StopTraining,MASK_PATH,train_labels,label,estimated_bits,luma,
                   Coder,no_synthesis,now,sha,DEVICE)
from targets import prefix
from process28 import relative
from rl_policy28 import sample


def unique_prefixes(owner,choices):
    """Same image + same signed edit set means exactly the same integers.

    Return one (step, trajectory) to replay per state, and a lookup table
    for all original occurrences, including the base and any STOP padding.
    """
    keys={}
    histories=[[] for _ in owner]
    table=[]
    reps=[]
    for step,updates in enumerate([[-1]*len(owner),*choices]):
        row=[]
        for j,a in enumerate(updates):
            if a>=0:
                histories[j].append(a)
            key=(owner[j],tuple(sorted(histories[j])))
            if key not in keys:
                keys[key]=len(reps)
                reps.append((step,j))
            row.append(keys[key])
        table.append(row)
    return reps,table


class TrainingEnvironment(StopTraining):
    """The policy receives only scene_input, never these training labels."""
    @torch.no_grad()
    def __init__(self,model):
        super().__init__(model,split80()[0])
        self.meta=read(CACHE/'labels.json')
        self.coder=Coder(model)
        self.checked=set()
        with train_labels(MASK_PATH) as masks:
            gt=torch.cat([label(masks,n).bool() for n in self.names])
        core=self.data['roi'].float()
        soft=.8*core+.18*F.max_pool2d(core,3,1,1)+.02*self.box.float()
        self.regions=torch.cat([gt.float(),soft,(~gt).float()],1)
        self.y0=luma(self.data['image'].float()/255.)
        assert self.regions.shape==(563,3,256,256)
        assert gt.flatten(1).any(1).all() and core.flatten(1).any(1).all()
        stamp('RL_ENVIRONMENT',len(self.names),'gt_pixels',int(gt.sum()))

    @torch.no_grad()
    def measure(self,ids,record,decode_batch=24):
        device=ids.device
        reps,table=unique_prefixes(record.owner.tolist(),record.choice.tolist())
        table=torch.tensor(table,device=device)
        net=self.model.net
        scores=[]
        for block in torch.tensor(reps,device=device).split(decode_batch):
            step,j=block.T
            index=ids[record.owner[j]]
            q0=self.data['y'].index_select(0,index).round()
            q=prefix(q0,record.moves.index_select(0,j),step)
            mu,sigma,corr=net.tca(self.h.index_select(0,index),q)
            image=net.g_s(q+.5*corr.tanh()).clamp(0,1)
            se=(luma(image)-self.y0.index_select(0,index)).square()
            errors=(se[:,None]*self.regions.index_select(0,index)).sum((2,3))
            bits=estimated_bits(net,SimpleNamespace(q=q,sigma=sigma,mu=mu))
            scores.append(torch.cat((errors,bits[:,None]),1))
        state=torch.cat(scores)[table]
        assert state.isfinite().all()
        assert torch.equal((state[1:]-state[:-1])[record.choice<0],
                           torch.zeros_like(state[1:][record.choice<0]))
        return state,table,len(reps)

    @torch.no_grad()
    def packets(self,indices,record,table):
        # Code the actual terminal q. A duplicate terminal gets the same file.
        details=[]; files={}
        sources=[indices[j] for j in record.owner.tolist()]
        for j,(idx,key,n) in enumerate(zip(sources,table[-1].tolist(),record.length.tolist())):
            name=self.names[idx]
            meta=self.meta[name]
            z=self.data['hyper'][idx:idx+1]
            if idx not in self.checked:
                base=self.coder.encode(self.data['y'][idx:idx+1].round(),z)
                assert len(base)==meta['base_size'] and sha(base)==meta['original_sha']
                self.checked.add(idx)
            if key not in files:
                if n:
                    packet=self.coder.encode(record.final[j:j+1],z)
                    assert packet[:4]==b'FLX1'
                    files[key]=(len(packet),sha(packet),j)
                else:
                    files[key]=(meta['base_size'],meta['original_sha'],j)
            size,packet_sha,prior=files[key]
            assert sources[prior]==idx and record.final[prior].equal(record.final[j])
            details.append(dict(name=name,base=meta['base_size'],trial=size,sha=packet_sha,
                                delta=size-meta['base_size']))
        return details

    @torch.no_grad()
    def collect_batch(self,policy,indices,cfg,terms):
        assert 0<len(indices)<=cfg.images and len(set(indices))==len(indices)
        ids=torch.tensor(indices,device=DEVICE)
        inp=scene_input(self.data,ids)
        t0=now()
        # The full group, including each STOP, is fixed before any decoding.
        block=self.model.net.g_s.register_forward_pre_hook(no_synthesis)
        try:
            record=sample(policy,inp,cfg)
        finally:
            block.remove()
        t1=now()
        metrics,table,count=self.measure(ids,record)
        t2=now()
        files=self.packets(indices,record,table)
        extra=torch.tensor([v['delta'] for v in files],device=ids.device)
        t3=now()
        q=terms.quality_score(metrics[0,:,:3],metrics[:,:,:3])
        changes=metrics[:,:,3]-metrics[0,:,3]
        grid=torch.arange(len(q),device=q.device)[:,None]
        n=torch.minimum(grid,record.length[None])
        phi=terms.potential(q,changes,n)
        step_rewards=phi[1:]-phi[:-1]
        total=terms.terminal(q[-1],extra,record.length)
        assert torch.allclose(step_rewards.sum(0),phi[-1],atol=1.e-4,rtol=1.e-4)
        assert step_rewards[record.choice<0].eq(0).all()
        b,g=len(ids),cfg.group
        scale=terms.scale(metrics[0,::g,:3])
        advantage=relative(step_rewards.reshape(-1,b,g),record.valid.reshape(-1,b,g),
                           total.view(b,g),scale,terms).flatten(1)
        assert torch.isfinite(advantage).all()
        logs=dict(images=b,paths=b*g,edits=int(record.length.sum()),unique_states=count,
                  attempts=sum(d['trial']!=d['base'] or d['sha']!=self.meta[d['name']]['original_sha']
                               for d in files),fallback=int((extra>0).sum()),decisions=int(record.valid.sum()),
                  mean_steps=float(record.length.float().mean()),avg_return=float(total.mean()),
                  avg_q=float(q[-1].mean()),mean_adv_abs=float(advantage[record.valid].abs().mean()),
                  immediate_abs=float(step_rewards[record.valid].abs().mean()),
                  immediate_sum=float(step_rewards.sum(0).mean()),
                  mean_delta_bytes=float(extra.float().mean()),sent_bytes_delta=int(extra.clamp_max(0).sum()),
                  policy_time=t1-t0,synthesis_time=t2-t1,packet_time=t3-t2)
        audit=dict(indices=indices,packets=files,actions=record.choice.cpu().int(),
                   old_logp=record.old.cpu(),valid=record.valid.cpu(),lengths=record.length.cpu(),
                   metrics=metrics.cpu(),reward=step_rewards.cpu(),total=total.cpu(),
                   advantage=advantage.cpu(),stats=logs)
        return inp,record,advantage,audit
