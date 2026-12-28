"""Experimental S24 endpoint scoring for development images only.

The input is the observation and completed sequence of model estimates, plus
the original indices and packet metadata. No re-synthesis, test encoding, or
label is available to the chooser. Training happens outside this module.
"""
import struct

import numpy as np
from scipy.special import expit


FEATURES = ('bits_adjusted','bits_per_sqrt_n','estimated_bits','packed_change',
            'signed_correction','step','savings','absolute_bits','symbol_bits',
            'absolute_model_shift','opened','closed','base_gap','base_groups_odd',
            'estimated_fraction','estimated_full','log_energy','log_area')


def bitmap(q, positions, change):
    """Count actual packed parent/child flags, excluding local range bounds.

    A 256-symbol child may be activated or closed by multiple edits. A parent
    always consumes one bit and adds four bits if any of its children is live.
    The complete map, not the individual parent groups, is padded to bytes.
    """
    v = np.asarray(q).ravel()
    positions,change = np.asarray(positions,dtype=int),np.asarray(change)
    assert len(v)==320*256 and len(set(positions))==len(positions)
    assert np.all((0<=positions)&(positions<len(v))) and np.all(np.abs(change)==1)
    idx = positions//256
    count = np.count_nonzero(v.reshape(320,256),axis=1)
    before = v[positions]
    delta = ((before+change)!=0).astype(int) - (before!=0).astype(int)
    entries = np.zeros((len(idx),320),dtype=np.int32)
    entries[np.arange(len(idx)),idx] = delta
    active = count[None,:] + np.cumsum(entries,axis=0)
    assert (active>=0).all() and (active<=256).all()
    old = (count>0).reshape(80,4).sum(1)
    new = (active>0).reshape(len(idx),80,4).any(2)
    changes = ((count[idx]+delta)>0).astype(int)-(count[idx]>0).astype(int)
    single = 4*(((old[idx//4]+changes)>0).astype(int)-(old[idx//4]>0).astype(int))
    groups = int(np.count_nonzero(old))
    size = lambda n: (80+4*n+7)//8
    bits = 8*(size(new.sum(1))-size(groups))
    return (groups,bits,bits-np.cumsum(single),
            ((count==0)&(active>0)).sum(1),((count>0)&(active==0)).sum(1))


def observe(q, packet, obs, history):
    """Construct the whole scoring matrix once. Only the selected path is visited."""
    import torch
    from edit_world import weighted
    if not history:
        return dict(x=[], gain=[], valid=[])
    cols = torch.stack([r.choice[0,0] for r in history])-1
    cols = cols[cols>=0]
    if not len(cols):
        return dict(x=[], gain=[], valid=[])
    raw = torch.stack([r.error[0,0] for r in history])[:len(cols)]
    bits = torch.stack([r.spent[0,0] for r in history])[:len(cols)]
    start = obs.distortion.initial[0]
    gain = weighted(start) - weighted(raw)
    ok = (gain>0) & (raw[:,3]<=1.01*start[3])
    scale = weighted(start).clamp_min(0)
    fraction = gain/(scale+1)
    full = 100*(raw[:,3]-start[3])/(start[3]+1)
    values = torch.stack((obs.ids[0,cols].float(),obs.delta[0,cols],obs.rate[0,cols],
                          obs.features[0,cols,7],obs.features[0,cols,10],
                          bits,gain,ok.float(),fraction,full),1).double().cpu().numpy()
    ids,delta,rate,symbol,saving,spent,gain_np,valid,frac,global_change = values.T
    groups,packed,corr,opened,closed = bitmap(q.detach().cpu().numpy(),ids.astype(int),delta)
    magic,h,w,_,_,nhead,nz=struct.unpack_from('>4s6I',packet)
    assert (magic,h,w)==(b'FLX1',256,256) and packet[28]==2
    baseline = float(obs.base_rate.reshape(-1)[0])
    gap = (len(packet)-28-nhead-nz)*8-(baseline-4*groups)
    index=np.arange(1,len(rate)+1)
    adjusted=spent+corr
    constant=lambda v:np.full(len(rate),float(v))
    x=np.column_stack((adjusted,adjusted/np.sqrt(index),spent,packed,corr,index,
                       saving.cumsum(),np.abs(rate).cumsum(),symbol.cumsum(),
                       np.abs(rate-symbol).cumsum(),opened,closed,constant(gap),
                       constant(groups%2),frac,global_change,constant(torch.log1p(scale)),
                       constant(torch.log1p(obs.area[0,0]))))
    assert x.shape==(len(cols),len(FEATURES)) and np.isfinite(x).all()
    return dict(x=x.tolist(),gain=gain_np.tolist(),valid=valid.astype(bool).tolist())


def probabilities(x,model):
    cols=model['columns']
    assert cols==list(FEATURES[:len(cols)]) and len(cols) in (2,len(FEATURES))
    z=(x[:,:len(cols)]-model['mean'])/model['scale']
    return expit(z.clip(-6,6) @ np.array(model['weight'])+model['bias'])


def choose(inputs,rule,model=None):
    """Choose exactly one final prefix or no edit. Choice zero returns the base file."""
    valid=np.array(inputs['valid'],dtype=bool)
    if not valid.any():
        return 0
    x=np.array(inputs['x'])
    gain=np.array(inputs['gain'])
    assert x.shape==(len(valid),len(FEATURES)) and np.isfinite(x).all()
    if rule in ('last','peak','bitmap'):
        safe=valid & (x[:,0 if rule=='bitmap' else 2]<=-3.)
        usable=safe if safe.any() else valid
        if rule!='peak':
            return int(np.flatnonzero(usable)[-1])+1
        score=gain
    elif rule in ('bits','calibrated'):
        assert len(model['columns'])==(2 if rule=='bits' else len(FEATURES))
        usable=valid
        score=gain*probabilities(x,model)
    else:
        raise ValueError('Unknown endpoint rule')
    return 1+int(np.argmax(np.where(usable,score,-np.inf)))
