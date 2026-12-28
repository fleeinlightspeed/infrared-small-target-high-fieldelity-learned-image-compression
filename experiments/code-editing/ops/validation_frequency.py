"""How often must the C16 network rescore candidates? Validation-only interventions."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from edit_world import advance, begin
from response_policy import current_features, proxy_score, static_features, Trace, valid_moves
from validation_decisions import Once, DIGEST


MODES = ['dense','cached2','cached4','cached16','first','alternate','rule']


@torch.no_grad()
def scheduled(obs,pair,steps,*,start_bits=None,fixed_steps=False):
    actor,mode,counter = pair
    assert not fixed_steps and mode in MODES and not counter and steps==16
    state = begin(obs)
    if start_bits is not None:
        state = state._replace(spent=state.spent+start_bits)
    static = static_features(obs)
    history = []
    counter.update(actor_calls=0,rule_calls=0,decisions=0)
    for t in range(steps):
        remaining = steps-t
        mask = valid_moves(obs,state,remaining)
        greedy = (mode=='rule' or (mode=='first' and t>0) or (mode=='alternate' and t%2==1))
        if greedy:
            logits = proxy_score(obs,state)
            logits[...,1:].masked_fill_(~mask,-torch.inf)
            counter['rule_calls'] += 1
        elif mode.startswith('cached'):
            period = int(mode[6:])
            if t%period==0:
                once = Once(actor)
                features = current_features(obs,state,static,remaining)
                counter['actor_calls'] += 1
            logits = once(features,mask)
        else:
            logits = actor(current_features(obs,state,static,remaining),mask)
            counter['actor_calls'] += 1
        choice = logits.argmax(-1)
        state = advance(obs,state,choice)
        history.append(Trace(choice,state.error,state.spent))
        counter['decisions'] += 1
        if not state.alive.any():
            break
    return history


def run(a):
    import eval_response
    import response_codec
    import validation_decisions
    from base import sha
    assert sha(a.manifest.read_bytes())==DIGEST
    frozen = json.loads(a.manifest.read_text())
    dense = next(r for r in frozen if r['name']=='C16')
    rule = next(r for r in frozen if r['name']=='C16_rule')
    assert dense['config']==rule['config']
    spec = [dict(rule if name=='rule' else dense,name=name,frequency=name) for name in MODES]
    a.out.mkdir(exist_ok=False)
    screen = a.out/'settings.json'
    screen.write_text(json.dumps(spec,indent=1))
    encode = eval_response.encode_variants
    meta = eval_response.record_meta

    def calculate(model,coder,x,c,box,variants,share):
        assert not share and list(variants)==MODES
        counts = {k:{} for k in MODES}
        methods = {k:((net,k,counts[k]),opts,basis) for k,(net,opts,basis) in variants.items()}
        outputs,z = encode(model,coder,x,c,box,methods,share)
        for k in MODES:
            info = outputs[k][2]
            assert info['passes']<=1
            stats = counts[k] or dict(actor_calls=0,rule_calls=0,decisions=0)
            assert info['planned']<=stats['decisions']<=info['planned']+int(info['stopped'])
            info.update(stats)
        return outputs,z

    def record(params,names):
        info = meta(params,names)
        for path in (Path(__file__),Path(validation_decisions.__file__)):
            info['source'][path.name] = sha(path.read_bytes())
        info['frozen_sha256'] = DIGEST
        return info

    with patch.object(response_codec,'plan',scheduled), \
         patch.object(eval_response,'encode_variants',calculate), \
         patch.object(eval_response,'record_meta',record):
        for split in ('val','hold'):
            params = argparse.Namespace(split=split,share=False,limit_memory=False,count=None,
                                        masks=a.masks,config=screen,out=a.out/('freq_'+split))
            eval_response.evaluate(params)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    run(p.parse_args())
