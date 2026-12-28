"""Ablate decision updates on the two validation subsets with a fixed policy.

Only the choice of actions changes. Original quadratic prefix accounting,
entropy masks, full-image checks and final FLX1 comparison stay in place.
Use --self-test for CPU-only synthetic checks without the codec or dataset.
"""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from edit_world import advance, begin
from response_policy import Trace, plan


MODES = ('full','once','diagonal','nostop')
KEYS = ('C16','C32','G32')
DIGEST = '5079b32ddbe6e76baf05be0e46d07f9d5a9c0937bbd71cd71a8407e137ba940b'


class Once:
    """Freeze all logits at the beginning of a local pass, reapplying legal masks."""
    def __init__(self,actor):
        self.actor = actor
        self.cache = None

    def __call__(self,features,valid):
        if self.cache is None:
            # STOP is pooled over currently admissible moves. Keep the raw
            # move logits in case a rate-saving action makes another legal.
            h = self.actor.body(features)
            mask = valid[...,None]
            mean = (h*mask).sum(-2)/mask.sum(-2).clamp_min(1)
            high = h.masked_fill(~mask,-torch.inf).amax(-2)
            high = torch.where(mask.any(-2),high,torch.zeros_like(high))
            stop = self.actor.stop(torch.cat((mean,high),-1))
            self.cache = stop,self.actor.move(h).squeeze(-1)
        stop,moves = self.cache
        return torch.cat((stop,moves.masked_fill(~valid,-torch.inf)),-1)


@torch.no_grad()
def controlled_plan(obs,pair,steps,*,start_bits=None,fixed_steps=False):
    actor,mode = pair
    assert not fixed_steps and mode in MODES and actor is not None
    if mode!='diagonal':
        policy = Once(actor) if mode=='once' else actor
        return plan(obs,policy,steps,start_bits=start_bits,fixed_steps=(mode=='nostop'))
    # All one-symbol features and all diagonal energies stay identical.
    cross = obs.distortion.cross
    eye = torch.eye(cross.size(-1),device=cross.device,dtype=cross.dtype)
    diagonal = obs.distortion._replace(cross=cross*eye[None,:,None,:])
    choices = plan(obs._replace(distortion=diagonal),actor,steps,start_bits=start_bits)
    # Give the existing prefix selector the *same* quadratic energy accounting
    # as in the full policy. Only scoring saw the independent-symbol model.
    state = begin(obs)
    if start_bits is not None:
        state = state._replace(spent=state.spent+start_bits)
    trace = []
    for step in choices:
        state = advance(obs,state,step.choice)
        trace.append(Trace(step.choice,state.error,state.spent))
    return trace


def run(a):
    import eval_response
    import response_codec
    from base import sha
    assert sha(a.manifest.read_bytes())==DIGEST
    original = json.loads(a.manifest.read_text())
    entries = []
    for key in KEYS:
        spec = next(r for r in original if r['name']==key)
        for mode in MODES:
            entries.append(dict(spec,name=key+'_'+mode,decision=mode))
    a.out.mkdir(exist_ok=False)
    config = a.out/'modes.json'
    config.write_text(json.dumps(entries,indent=1))
    # Scope the intervention to this process and this validation-only run.
    # Leave the original encoder, evaluator and on-disk sources untouched.
    load = eval_response.read_config
    meta = eval_response.record_meta

    def policies(path):
        variants = load(path)
        for entry in entries:
            key = entry['name']
            actor,opts,world = variants[key]
            assert not opts.fixed and not opts.refine
            variants[key] = (actor,entry['decision']),opts,world
        return variants

    def metadata(args,names):
        record = meta(args,names)
        record['source'][Path(__file__).name] = sha(Path(__file__).read_bytes())
        record['frozen_sha256'] = DIGEST
        return record

    with patch.object(response_codec,'plan',controlled_plan), \
         patch.object(eval_response,'read_config',policies), \
         patch.object(eval_response,'record_meta',metadata):
        for split in ('val','hold'):
            args = argparse.Namespace(config=config,split=split,masks=a.masks,share=False,
                                      limit_memory=False,count=None,out=a.out/('dec_'+split))
            eval_response.evaluate(args)


def self_test():
    from edit_world import observe
    from response_policy import ResponseActor, current_features, static_features, valid_moves
    from test_response_policy import fake
    torch.manual_seed(1729)
    torch.set_num_threads(1)
    actor = ResponseActor().eval()
    bank = fake()
    bank['valid'][0].zero_()
    bank['valid'][1,8:] = False
    obs = observe(bank,torch.arange(12))
    s = begin(obs)
    f = current_features(obs,s,static_features(obs),8)
    mask = valid_moves(obs,s,8)
    once = Once(actor)
    restricted = mask.clone()
    restricted[...,0] = False
    initial = once(f,restricted)
    torch.testing.assert_close(initial,actor(f,restricted))
    reopened = once(f+5,mask)
    torch.testing.assert_close(reopened[...,1:],actor(f,mask)[...,1:])
    torch.testing.assert_close(reopened[...,0],initial[...,0])
    for mode in MODES:
        start = torch.full_like(s.spent,1.5)
        state = s._replace(spent=start)
        trace = controlled_plan(obs,(actor,mode),8,start_bits=start)
        first = plan(obs,actor,8,start_bits=start,fixed_steps=mode=='nostop')
        assert trace[0].choice.equal(first[0].choice)
        for t,step in enumerate(trace):
            legal = valid_moves(obs,state,8-t)
            ix = (step.choice-1).clamp_min(0).unsqueeze(-1)
            assert ((step.choice==0)|legal.gather(-1,ix).squeeze(-1)).all()
            state = advance(obs,state,step.choice)
            assert step.spent.equal(state.spent) and step.error.equal(state.error)
            if mode in ('full','nostop'):
                assert step.choice.equal(first[t].choice)
        if mode=='nostop':
            assert len(trace)==8
    print('Decision controls, dynamic feasibility, first actions and quadratic prefix replay OK')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--masks',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--self-test',action='store_true')
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    if a.self_test:
        self_test()
    elif a.manifest and a.masks and a.out:
        run(a)
    else:
        p.error('Need --manifest, --masks and --out')
