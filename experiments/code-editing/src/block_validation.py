"""Model selection on held-out train images via unmodified single-image ROI policy."""
from copy import copy
import math

import torch

from base import sha
from dynamic_graph import GraphActor
from policy_metrics import check_frame, score, aggregate
from reduced_roi import encode_roi


@torch.no_grad()
def validate(bank,names,tag):
    """No labels are visible when choosing actions, endpoints or bytes."""
    if not set(names)<=set(bank.folds['hold']+bank.folds['val']):
        raise ValueError('Not a held-out set')
    actor=GraphActor(bank.actor.requires_grad_(False).eval())
    rows=[]
    baselines=[]
    calls=[]
    try:
        for i,name in enumerate(names):
            start,truth=bank.get(name)
            if start is None:
                raise RuntimeError('No detection in the development set, include unedited L')
            scene=start.scene
            cache=copy(scene.cache)
            cache.params=cache.params.copy()
            calls.clear()
            hook=bank.net.g_s.register_forward_hook(lambda *_:calls.append(1))
            try:
                packet,q,info=encode_roi(bank.net,bank.coder,scene._replace(cache=cache),
                      actor,bank.options,bank.templates,job=bank.job,
                      predictor=bank.predictor,refiner=bank.delta.estimate)
            finally:
                hook.remove()
            assert len(calls)==info['reconstructions']==int(bank.one)
            assert len(packet)<=len(scene.packet) and cache.calls<=2
            decoded=check_frame(bank.coder,packet,q,scene.r)
            state=scene.state
            row=score(name,tag,state.image,state.core,truth.gt,packet,decoded,int(q.ne(state.q).sum()))
            row.update(reason=info['reason'],passes=info['passes'],planned=info['planned'],
                       calls=len(calls),L_size=len(scene.packet),L_sha=sha(scene.packet))
            if name not in bank.baselines:
                baseline=check_frame(bank.coder,scene.packet,state.q,scene.r)
                bank.baselines[name]=score(name,'L',state.image,state.core,truth.gt,scene.packet,baseline,0)
            base=bank.baselines[name]
            row['L_sse']=base['sse']
            rows.append(row)
            baselines.append(base)
    finally:
        bank.actor.requires_grad_(True)
    metrics=aggregate(rows)
    base=aggregate(baselines)
    metrics.update(gain=metrics['target']-base['target'],small_gain=metrics['small']-base['small'],
        background_change=metrics['bg']-base['bg'],calls=sum(r['calls'] for r in rows),
        bytes_fallback=sum(r['reason']=='bytes' for r in rows),
        worse=sum(r['sse']>r['L_sse'] for r in rows))
    return rows,metrics
