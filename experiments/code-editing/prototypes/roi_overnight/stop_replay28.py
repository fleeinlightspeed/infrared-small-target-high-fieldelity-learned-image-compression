"""Independent CPU replay of every STOP label and saved final training loss."""
import math
import torch
from shared28 import POINTS
from halt import StopHead


def endpoint_targets(length,errors,bits):
    assert errors.ndim==3 and errors.shape[:2]==bits.shape
    n,p=bits.shape
    assert p==len(POINTS) and errors.shape[-1]==4
    steps=torch.tensor(POINTS).expand(n,-1).minimum(length[:,None])
    first=steps[:,1:]>steps[:,:-1]
    quality=errors[:,:,0]*.8+errors[:,:,1]*.18+errors[:,:,2]*.02
    ok=first & (quality[:,1:]<quality[:,:1]) & (errors[:,1:,3]<=errors[:,:1,3]*1.01)
    safe=ok & (bits[:,1:]-bits[:,:1]<=-3.)
    eligible=torch.where(safe.any(-1,keepdim=True),safe,ok)
    pick=quality[:,1:].masked_fill(~eligible,torch.inf).argmin(-1,keepdim=True)
    selected=steps[:,1:].gather(1,pick).squeeze(1)
    return selected.masked_fill(~ok.any(-1),0)


@torch.no_grad()
def replay(records,hist):
    length,target=records['length'],records['target']
    assert length.shape==target.shape==(563,)
    assert (length>=0).all() and (length<=32).all()
    assert torch.isfinite(records['errors']).all() and torch.isfinite(records['bits']).all()
    labels=endpoint_targets(length,records['errors'],records['bits'])
    assert labels.equal(target)
    x=records['input']
    assert x.shape==(563,32,15) and torch.isfinite(x).all()
    t=torch.arange(32)[None]
    active=t<length[:,None]
    assert (records['moves'][:,:,1].abs()==active.long()).all()
    assert (records['moves'][:,:,0].eq(-1)==~active).all()
    w=active.float()/(t+1).sqrt()
    w=w/w.sum(1,keepdim=True).clamp_min(1.)
    head=StopHead()
    head.load_state_dict(hist['heads'][-1])
    if active.any():
        used=x[active]
        assert torch.allclose(head.center,used.mean(0),atol=1.e-6,rtol=1.e-6)
        assert torch.allclose(head.scale,used.std(0,unbiased=len(used)>1).clamp_min(.01),atol=1.e-6,rtol=1.e-6)
    logits=head(x)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(
             logits,(t>=labels[:,None]).float(),weight=w,reduction='sum')/len(labels)
    assert math.isclose(float(loss),hist['loss'][-1],abs_tol=1.e-6,rel_tol=1.e-6)
    actual=torch.where(active & (logits<0.),32,t).amin(1).minimum(length)
    assert (actual<=length).all()
    return dict(base_mean=float(length.float().mean()),target_mean=float(labels.float().mean()),
                head_mean=float(actual.float().mean()),prefix_labels=len(labels),
                zero_target=int((labels==0).sum()),zero_prediction=int((actual==0).sum()),
                target_16plus=int((labels>=16).sum()),prediction_16plus=int((actual>=16).sum()),
                full_length=int((length==32).sum()),mean_absolute_gap=float((actual-labels).abs().float().mean()),
                preempted=int((actual<length).sum()),bce=float(loss))


@torch.no_grad()
def terminal_scores(root,doc,out):
    """At each actual validation stop, determine which head asked to end.

    Use the recorded integer state, not a fitted or predicted trajectory.
    Reconstruct the endpoint on CPU from the validation cache. Numerical
    disagreement with the recorded decision is counted separately.
    """
    from pathlib import Path
    from shared28 import scene_input,read,load,digest,from_checkpoint
    from halt import features
    from measure_fraction import write_csv
    labels=read(root/'encoded/labels.json')
    records=doc['records']
    assert len(records)==80
    collated=[]
    for record in records:
        key=record['name']
        m=labels[key]
        path=root/'encoded'/m['group']/Path(key).with_suffix('.pt')
        assert digest(path)==m['cache_sha']
        collated.append(load(path))
    rows=[]
    summary=[]
    for tag,sha in doc['sha'].items():
        if tag=='P':
            file=root/'reference/P.pt'
        elif tag=='GRPO':
            sel=read(root/'grpo/selection.json')['best']
            file=root/'grpo'/sel['trial']/f"block_{sel['block']:04d}.pt"
        else:
            sel=read(root/tag/'selection.json')
            file=root/tag/'policy'/f"epoch_{sel['best']:03d}.pt"
        assert digest(file)==sha
        policy=from_checkpoint(file)
        group=[]
        for s in range(0,80,8):
            batch={k:torch.stack([r[k] for r in collated[s:s+8]]) for k in collated[0]}
            inp=scene_input(batch,slice(None))
            scene=policy.prepare(inp)
            q=scene.q0.contiguous().clone()
            info=[]
            for j,example in enumerate(records[s:s+8]):
                raw=example['own'][tag]
                t=raw['stop']
                for k,d in raw['path'][:t]:
                    q[j].view(-1)[k]+=d
                assert int((q[j]!=scene.q0[j]).sum())==t
                info.append((example['name'],t))
            pred,now=policy.base.predict_state(scene,q,32)
            aux=policy.head(features(scene,q,32,pred,now))
            for j,(name,t) in enumerate(info):
                a=float(pred.stop[j])
                b=float(aux[j])
                reason=('limit' if t==32 else 'empty' if not bool(scene.local[j].any())
                        else 'both' if min(a,b)>=0 else 'base' if a>=0 else 'learned' if b>=0 else 'mismatch')
                group.append(dict(model=tag,name=name,attempted=t,source=reason,
                            base_logit=a,learned_logit=b))
        assert len(group)==80
        rows.extend(group)
        counts={k:sum(r['source']==k for r in group) for k in
                ('base','learned','both','limit','empty','mismatch')}
        assert sum(counts.values())==80
        summary.append(dict(model=tag,images=len(group),**counts))
    write_csv(out/'validation_stop_source.csv',summary)
    write_csv(out/'validation_stop_logits.csv',rows)
    return summary
