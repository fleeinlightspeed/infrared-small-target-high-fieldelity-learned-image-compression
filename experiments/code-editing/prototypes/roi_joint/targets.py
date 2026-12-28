"""Offline G32 labels and exact state construction, isolated from inference code."""
from pathlib import Path
import json
import torch
from torch.nn import functional as F
from joint import SIZE, Inputs, action_id
from labels import groups, digest, FROZEN_SHA


def read_split(cache, soft, split, device, limit=0):
    if split not in ('fit','val'):
        raise ValueError('Training can only load fit or val')
    manifest = json.loads((soft/'manifest.json').read_text())
    assert manifest['config_sha']==FROZEN_SHA and manifest['labels_sha']==digest(cache/'labels.json')
    if not limit:
        summary=json.loads((soft/'complete.json').read_text())
        assert all(summary[k]==v for k,v in manifest.items())
    all_labels=json.loads((cache/'labels.json').read_text())
    names=[n for n in groups()[split] if all_labels[n]['moves']]
    if limit:
        names=names[:limit]
    n=len(names)
    moves=torch.zeros(n,32,2,dtype=torch.long)
    ids=torch.zeros(n,33,72,dtype=torch.long)
    logits=torch.full((n,33,72),-torch.inf)
    # Inactive rows (padding or STOP) need a finite dummy softmax.
    logits[:,:,0]=0.
    counts=[]
    stops=[]
    images=[]
    for j,name in enumerate(names):
        meta=all_labels[name]
        assert meta['name']==name and meta['group']==split
        rel=Path(split)/Path(name).with_suffix('.pt')
        assert digest(cache/rel)==meta['cache_sha']
        d=torch.load(cache/rel,map_location='cpu',weights_only=True)
        images.append({k:d[k] for k in ('image','roi','y','mu','sigma')})
        label=torch.load(soft/rel,map_location='cpu',weights_only=True)
        assert label['name']==name and label['teacher_sha']==meta['teacher_sha']
        a=torch.tensor(meta['moves'])
        length=len(a)
        assert 1<=length<=32 and (not meta['stop'] or length<32)
        assert len(set(a[:,0].tolist()))==length and (a[:,1].abs()==1).all()
        ref=action_id(a[:,0],a[:,1])
        ix,z=label['ids'].long(),label['logits'].float()
        assert ix.shape==z.shape==(length,72)
        valid=torch.isfinite(z)
        assert (valid | z.isneginf()).all() and valid.any(1).all()
        assert ix.min()>=0 and ix.max()<SIZE
        assert torch.equal(ix.gather(1,z.argmax(1)[:,None])[:,0],ref)
        assert (label['stop_logits']<=z.max(1).values).all()
        # Both signs at every previously modified coefficient must be unavailable.
        prior=torch.arange(length)[None,:]<torch.arange(length)[:,None]
        collision=(ix[:,:,None]//2 == ref[None,None,:]//2) & prior[:,None,:]
        assert not (collision.any(2)&valid).any()
        ids[j,:length]=ix
        logits[j,:length]=z
        moves[j,:length]=a
        counts.append(length)
        stops.append(int(meta['stop']))
    batch={k:torch.stack([s[k] for s in images]).to(device) for k in images[0]}
    batch.update(ids=ids.to(device),logits=logits.to(device),moves=moves.to(device),
                 length=torch.tensor(counts,device=device),stop=torch.tensor(stops,device=device))
    if not limit:
        assert sum(counts)==summary['moves'][split]
    return batch,names,[k+s for k,s in zip(counts,stops)]


def scene_input(data, idx):
    y=data['y'][idx]
    return Inputs(data['image'][idx].float()/255.,data['roi'][idx],y,y.round(),
                  data['mu'][idx],data['sigma'][idx])


def prefix(q0, acts, t):
    """Apply only the actions strictly before t, never the current target."""
    keep=torch.arange(acts.size(1),device=t.device)[None,:]<t[:,None]
    update=(acts[:,:,1]*keep).to(q0)
    return q0.flatten(1).scatter_add(1,acts[:,:,0],update).view_as(q0)


def objective(pred, idx, z, stopping, temperature, mass_weight=1.):
    """Global signed-action CE and independently supervised STOP.
    Fractional mass_weight reduces pressure on actions that G32 never considered.
    Validation always uses the committed action's global negative log likelihood.
    """
    raw=pred.logits.flatten(1).float()
    stop=pred.stop.float()
    finite=z.isfinite()
    # A STOP has a dummy index, which may itself have been previously edited.
    small=raw.gather(1,idx).masked_fill(stopping[:,None],0.)
    global_z=torch.logsumexp(raw,1)
    best=z.argmax(1,keepdim=True)
    hard=small.gather(1,best).squeeze(1)
    expected=hard if temperature==0 else ((z/temperature).softmax(1)*small.masked_fill(~finite,0.)).sum(1)
    move_loss=global_z-expected
    if mass_weight!=1.:
        local_z=torch.logsumexp(small.masked_fill(~finite,-torch.inf),1)
        move_loss=move_loss-(1.-mass_weight)*(global_z-local_z)
    stop_loss=F.binary_cross_entropy_with_logits(stop,stopping.float(),reduction='none')
    loss=move_loss.masked_fill(stopping,0.)+stop_loss
    nll=(global_z-hard).masked_fill(stopping,0.)+stop_loss
    return loss, nll.detach()
