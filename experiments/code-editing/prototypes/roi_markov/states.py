"""Training states. All policy inputs are reconstructed from original encoder caches.

No future moves, actor proposals, reconstruction errors, or order tokens are
exposed as policy input. Padded history is only a sparse storage format for Qt.
"""
from pathlib import Path
import json
import torch

from markov import action_id
from joint import SIZE
from labels import digest,FROZEN_SHA
from targets import prefix,scene_input


def read_visited(folder, group, cache, names, device, include_initial=False, with_grad=False):
    assert group in ('fit','val')
    m=json.loads((folder/'manifest.json').read_text())
    assert m['config']==FROZEN_SHA and m['labels']==digest(cache/'labels.json')
    assert group in m['groups'] and set(names).issubset(m['names'])
    if group=='fit':
        summary=json.loads((folder/'complete.json').read_text())
        assert summary['manifest']==digest(folder/'manifest.json')
        if m['initial'] and min(m['caps'])>=8:
            check=json.loads((folder/'initial_check.json').read_text())
            assert check['total']==check['same']==check['support']
    rows=[]
    slots=[]
    for j,name in enumerate(names):
        item=torch.load(folder/group/Path(name).with_suffix('.pt'),weights_only=True,map_location='cpu')
        assert item['name']==name and item['student']==m['student']
        moves=torch.zeros(32,2,dtype=torch.long)
        path=item['path']
        assert len(path)<=item['cap']<=32 and len(set(a for a,d in path))==len(path)
        assert all(0<=a<81920 and abs(d)==1 for a,d in path)
        if path:
            moves[:len(path)]=torch.tensor(path)
        assert sorted(set(item['times']))==item['times']
        local=[]
        for k,t in enumerate(item['times']):
            assert 0<=t<=len(path) and t<item['cap']
            if t==0 and not include_initial:
                continue
            idx,z=item['ids'][k].long(),item['logits'][k].float()
            stop=item['stop'][k].bool()
            assert z.shape==idx.shape==(72,) and idx.min()>=0 and idx.max()<SIZE
            live=z.isfinite()
            assert (live|z.isneginf()).all() and bool(stop)==bool(item['stop_logit'][k]>=z.max())
            active=idx[live]//2
            assert active.unique().numel()==len(active)
            taken=action_id(moves[:t,0],moves[:t,1])//2
            assert not torch.isin(active,taken).any()
            if stop:
                # A finite dummy move prevents softmax(-inf) on terminal examples.
                z=torch.full_like(z,-torch.inf)
                z[0]=0.
                idx=torch.zeros_like(idx)
            row=dict(image=torch.tensor(j),t=torch.tensor(t),cap=torch.tensor(item['cap']),
                     history=moves,stop=stop,ids=idx,logits=z)
            if with_grad:
                row['grad']=item['grad'][k]
            local.append(len(rows))
            rows.append(row)
        slots.append(local)
    if not rows:
        raise ValueError('Empty state collection')
    return {k:torch.stack([r[k] for r in rows]).to(device) for k in rows[0]},slots


def initial_states(data,lens):
    n=len(lens)
    rows=[]; slots=[]
    for i,length in enumerate(lens):
        slots.append(list(range(len(rows),len(rows)+length)))
        rows.extend((i,t) for t in range(length))
    image,t=torch.tensor(rows,device=data['y'].device).T
    states=dict(image=image,t=t,cap=torch.full_like(t,32),history=data['moves'][image],
                stop=t==data['length'][image],ids=data['ids'][image,t],logits=data['logits'][image,t])
    assert len(slots)==n
    return states,slots


def merge(parts):
    keys=parts[0][0].keys()
    joined={k:torch.cat([d[k] for d,_ in parts]) for k in keys}
    slots=[[] for _ in parts[0][1]]
    offset=0
    for data,assignment in parts:
        assert len(assignment)==len(slots)
        for dest,ids in zip(slots,assignment):
            dest.extend(i+offset for i in ids)
        offset+=len(data['t'])
    return joined,slots


def batches(ref,visits,batch,share,rng=None,prob=.5):
    """Match number of updates and the image mix to the offline control.

    For training, replace a fraction of expert states by samples from the
    student's visited states for that same image. Validation never resamples.
    """
    offset=sum(map(len,ref))
    chunks=[]
    for i,ids in enumerate(ref):
        chosen=list(ids)
        if rng is not None:
            rng.shuffle(chosen)
            pool=visits[i] if visits else []
            # Consume the same amount of shuffle randomness even in the control.
            draws=[(rng.random(),rng.random()) for _ in chosen]
            chosen=[offset+pool[int(b*len(pool))] if pool and a<prob else s
                    for s,(a,b) in zip(chosen,draws)]
        for j in range(0,len(chosen),share):
            chunks.append((i,chosen[j:j+share]))
    if rng is not None:
        rng.shuffle(chunks)
    for j in range(0,len(chunks),batch):
        part=chunks[j:j+batch]
        images=[];owners=[]; rows=[]
        for owner,(image,steps) in enumerate(part):
            images.append(image)
            owners.extend([owner]*len(steps))
            rows.extend(steps)
        yield images,owners,rows


def inputs(net,images,data,bundle):
    device=images['image'].device
    ids,owner,row=[torch.as_tensor(v,device=device) for v in bundle]
    scene=net.prepare(scene_input(images,ids))
    q=prefix(scene.q0[owner],data['history'][row],data['t'][row])
    return scene,q,data['cap'][row],owner,row
