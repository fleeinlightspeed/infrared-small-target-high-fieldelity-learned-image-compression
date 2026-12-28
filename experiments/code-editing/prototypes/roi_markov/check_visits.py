"""Audit sparse state representations and student-state labels on CPU or GPU.

Re-run the collecting policy and compare actual Qt, not a trajectory reward.
"""
import argparse
from pathlib import Path
import json
import torch
from markov import from_checkpoint,action_id
from targets import scene_input,prefix
from labels import digest,FROZEN_SHA


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    meta=json.loads((a.visited/'manifest.json').read_text())
    assert meta['config']==FROZEN_SHA
    assert meta['student']==digest(a.source)
    assert meta['labels']==digest(a.cache/'labels.json')
    labels=json.loads((a.cache/'labels.json').read_text())
    policy=from_checkpoint(a.source,a.device)
    check=from_checkpoint(a.check,a.device)
    result=dict(images=0,paths=0,states=0,stops=0,noninitial=0,different_teacher_state=0,
                exact_choice=0,permuted_equal=0,flip_count=0,flip_logits=0,flip_choice=0)
    for name in meta['names']:
        info=labels[name]
        if info['group']!=a.group:
            continue
        rel=Path(a.group)/Path(name).with_suffix('.pt')
        assert digest(a.cache/rel)==info['cache_sha']
        data=torch.load(a.cache/rel,weights_only=True,map_location=a.device)
        record=torch.load(a.visited/rel,weights_only=True,map_location='cpu')
        assert name==record['name'] and meta['student']==record['student']
        x=scene_input({k:v[None] for k,v in data.items()},[0])
        last,moves=policy.rollout(x,record['cap'])
        actions=[[int(m.index[0]),int(m.delta[0])] for m in moves if m.delta[0]]
        result['images']+=1
        result['paths']+=int(actions==record['path'])
        sc=check.prepare(x)
        for j,t in enumerate(record['times']):
            edits=record['path'][:t]
            assert t==len(edits)<record['cap'] and len(set(i for i,d in edits))==t
            signed={(i%256)*320+i//256 for i,d in edits}
            idx=record['ids'][j]
            z=record['logits'][j]
            valid=idx[z.isfinite()].tolist()
            assert not signed.intersection(i//2 for i in valid)
            stop=record['stop'][j].item()
            assert stop==bool(record['stop_logit'][j]>=z.max())
            if stop:
                same=t==len(record['path'])
            elif t<len(record['path']):
                i,d=record['path'][t]
                same=(i%256*640+i//256*2+int(d>0))==int(idx[z.argmax()])
            else:
                same=False
            result['exact_choice']+=int(same)
            result['stops']+=int(stop)
            result['states']+=1
            if t==0:
                continue
            result['noninitial']+=1
            result['different_teacher_state']+=int(sorted(edits)!=sorted(info['moves'][:t]))
            def apply(p):
                return prefix(x.q,torch.tensor([p],device=a.device),torch.tensor([t],device=a.device))
            q=apply(edits)
            baseline=check.predict(sc,q,record['cap'])
            if t>=2:
                alt=apply(edits[::-1])
                other=check.predict(sc,alt,record['cap'])
                assert q.equal(alt) and other.logits.equal(baseline.logits) and other.stop.equal(baseline.stop)
                result['permuted_equal']+=1
            i,d=edits[-1]
            flip=check.predict(sc,apply(edits[:-1]+[[i,-d]]),record['cap'])
            assert baseline.logits.isfinite().equal(flip.logits.isfinite())
            result['flip_count']+=1
            result['flip_logits']+=int(not baseline.logits.equal(flip.logits))
            result['flip_choice']+=int(baseline.logits.argmax()!=flip.logits.argmax())
    assert result['images']>0
    print(json.dumps(result,indent=2))
    a.out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('visited','cache','source','check','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--group',choices=['fit','val'],default='val')
    p.add_argument('--device',default='cpu')
    run(p.parse_args())
