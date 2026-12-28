"""Exact-state reuse for offline stop supervision. Does not run at inference."""
from types import SimpleNamespace

import torch

from shared28 import (BASE,POINTS,WORK,fix_precision,from_checkpoint,load,save,
                      scene_input,split80,stamp,write)
from dev28 import (DEVICE,Model,StopTraining,estimated_bits,regions,select,luma,
                   visit,now,State)
from targets import prefix


def keys(moves,length):
    for im,(path,n) in enumerate(zip(moves.tolist(),length.tolist())):
        active=path[:n]
        assert len({ix for ix,d in active})==n
        assert all(abs(d)==1 and 0<=ix<81920 for ix,d in active)
        code=[ix*2+int(d>0) for ix,d in active]
        for k in POINTS:
            yield (im,tuple(sorted(code[:k])))


class CachedEndpoints(StopTraining):
    def __init__(self,model,names):
        super().__init__(model,names)
        self.lookup={}
        self.rois=regions(SimpleNamespace(core=self.data['roi'],box=self.box))
        self.y0=luma(self.data['image'].float()/255.)

    def ingest(self,r):
        assert r['names']==self.names
        targets=torch.cat((r['errors'],r['bits'][:,:,None]),2).flatten(0,1).tolist()
        for pair,v in zip(keys(r['moves'],r['length']),targets):
            if pair not in self.lookup:
                self.lookup[pair]=v

    @torch.no_grad()
    def collect(self,actor,batch=24,decode_batch=24):
        start=now()
        device=self.h.device
        actor.eval()
        n=len(self.names)
        parts=[]
        for j in range(0,n,batch):
            inp=scene_input(self.data,slice(j,min(n,j+batch)))
            f,moves,length,_=visit(actor,inp,POINTS)
            parts.append((f,moves,length))
        f,moves,length=[torch.cat(group).cpu() for group in zip(*parts)]
        del parts
        keylist=list(keys(moves,length))
        missing={}
        for code in keylist:
            if code not in self.lookup:
                missing.setdefault(code,(code[0],len(code[1])))
        needed=list(missing)
        row=torch.tensor(list(missing.values()),device=device,dtype=torch.long).reshape(-1,2)
        net=self.model.net
        # visit() pads after a base STOP with (-1, 0). scatter_add checks
        # every index, even when its associated increment has been zeroed.
        # Keep the recorded path intact and give padding a valid dummy index.
        inactive=torch.arange(moves.shape[1])[None,:]>=length[:,None]
        assert (moves[:,:,0].eq(-1)==inactive).all()
        assert (moves[:,:,1].eq(0)==inactive).all()
        paths=moves.clone()
        paths[:,:,0].masked_fill_(inactive,0)
        paths=paths.to(device)
        values=[]
        actions_seconds=now()-start
        for block in row.split(decode_batch) if len(row) else ():
            ix,t=block.T
            q0=self.data['y'].index_select(0,ix).round()
            q=prefix(q0,paths.index_select(0,ix),t)
            mu,sd,corr=net.tca(self.h.index_select(0,ix),q)
            rec=net.g_s(q+.5*corr.tanh()).clamp(0,1)
            err=(luma(rec)-self.y0.index_select(0,ix)).square()
            se=(self.rois.index_select(0,ix)*err[:,None]).sum((2,3))
            bits=estimated_bits(net,SimpleNamespace(q=q,mu=mu,sigma=sd))
            values.append(torch.cat((se,bits[:,None]),1))
        if values:
            result=torch.cat(values).cpu()
            assert len(result)==len(needed) and result.isfinite().all()
            self.lookup.update(zip(needed,result.tolist()))
        scores=torch.tensor([self.lookup[code] for code in keylist]).view(n,len(POINTS),5)
        errors,bits=scores[:,:,:4].contiguous(),scores[:,:,4].contiguous()
        targets=torch.tensor([select(int(k),POINTS,e,b) for k,e,b in zip(length,errors,bits)])
        assert (targets<=length).all() and f.isfinite().all() and errors.isfinite().all()
        stats=dict(all=len(keylist),new=len(needed),reused=len(keylist)-len(needed),
                   unique=len(self.lookup),action_s=round(actions_seconds,3),
                   seconds=round(now()-start,3))
        return dict(names=self.names,input=f,moves=moves,length=length,errors=errors,bits=bits,
                    target=targets,cache=stats)


def pilot():
    fix_precision()
    cache=CachedEndpoints(Model('L'),split80()[0])
    actor=from_checkpoint(BASE/'stop/chosen.pt',DEVICE).base
    current=cache.collect(actor)
    prev=load(BASE/'endpoints/fit.pt')
    assert current['names']==prev['names']
    diff={k:int((prev[k]!=current[k]).sum()) for k in ('length','moves','target')}
    stamp('CACHE_COMPARISON',diff,current['cache'])
    assert not diff['length'] and not diff['moves']
    other=cache.collect(actor)
    assert other['cache']['new']==0
    for k in ('moves','length','target','errors','bits'):
        assert torch.equal(current[k],other[k])
    stamp('CACHE_REPEAT',other['cache'])
    write(WORK/'prefix_check.json',dict(compare=diff,initial=current['cache'],repeat=other['cache']))


if __name__=='__main__':
    pilot()
