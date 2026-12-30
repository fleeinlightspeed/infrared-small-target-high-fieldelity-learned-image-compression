"""Train the stepwise model, logging the minibatch and sampling stream."""
from pathlib import Path
import json, hashlib,torch,os
import train_response as train

subset0=train.subset
prepare0=train.prepare
collect0=train.collect
imitate0=train.imitate
trace=[]
def subset(data,ix):
    trace.append(dict(indices=ix.tolist()))
    return subset0(data,ix)
def prepare(data,d,k):
    if trace:trace[-1].update(d=d,k=k)
    return prepare0(data,d,k)
def audit_rng():
    s=torch.cuda.get_rng_state() if torch.cuda.is_available() else torch.get_rng_state()
    trace[-1].update(rng=hashlib.sha256(s.cpu().numpy().tobytes()).hexdigest())
def collect(*args,**kwargs):
    audit_rng()
    return collect0(*args,**kwargs)
def imitate(*args,**kwargs):
    audit_rng()
    return imitate0(*args,**kwargs)
if __name__=='__main__':
    a=train.arguments()
    assert (a.epochs>0) != (a.warm>0)
    train.subset=subset
    train.prepare=prepare
    train.collect=collect
    train.imitate=imitate
    train.train(a)
    n=a.epochs+a.warm
    bs=a.batch if a.epochs else a.warm_batch
    m=(583+bs-1)//bs
    assert len(trace)==n*m
    for k in range(n):
        assert sorted(i for r in trace[k*m:k*m+m] for i in r['indices'])==list(range(583))
    out=a.out/'sampling.json'
    out.write_text(json.dumps(trace)+'\n')
    print('batches',len(trace),'sha',train.digest(out))

