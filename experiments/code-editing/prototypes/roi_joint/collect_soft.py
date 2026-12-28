"""Replay frozen G32, preserving every finite signed move score on accepted prefixes.

No ground-truth labels are read. Only fit and validation scores are collected.
The previous run's committed actions and packet hashes serve as exact references.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/'roi_policy_v1'), str(ROOT/'src')]
from labels import FROZEN_SHA, digest, groups, labels
from base import DEVICE, Model, sha
from pack import Coder
from policy_data import train_images
from response_infer import load_policy
import response_codec
from seq_reinforce import prepare


def record_plan(segments):
    plan = response_codec.plan

    def collect(obs, actor, steps, **kwargs):
        assert steps <= 8 and not kwargs.get('fixed_steps')
        out = []
        hook = actor.register_forward_hook(lambda m, args, y: out.append(y[0, 0].detach().clone()))
        try:
            trace = plan(obs, actor, steps, **kwargs)
        finally:
            hook.remove()
        z = torch.stack(out)
        assert z.shape == (len(trace), 73)
        assert torch.equal(z.argmax(-1), torch.stack([r.choice[0,0] for r in trace]))
        segments.append((obs.ids[0].long().cpu(), obs.delta[0].long().cpu(), z.cpu()))
        return trace
    return collect


def align(segments, path, moves):
    # Student action layout [cell,channel,sign]. Unscored columns have -inf.
    ids, scores, stop_logits, segs = [], [], [], []
    used = set()
    n_in_block = [0] * len(segments)
    for entry, (pos, sign) in zip(path, moves):
        seg = entry['segment']-1
        ix, d, table = segments[seg]
        z = table[n_in_block[seg]]
        n_in_block[seg] += 1
        j = entry['column']
        assert j == int(z.argmax())-1 >= 0
        assert (pos, sign) == (entry['position'], entry['delta']) == (int(ix[j]), int(d[j]))
        assert (torch.isfinite(z) | z.isneginf()).all() and torch.isfinite(z[0])
        ok = z[1:].isfinite()
        choices = ix[ok].tolist()
        assert len(choices) == len(set(choices)) and not set(choices).intersection(used)
        assert (d[ok].abs()==1).all() and min(choices)>=0 and max(choices)<81920
        used.add(pos)
        compact = (ix%256)*640 + (ix//256)*2 + (d>0).long()
        ids.append(compact.masked_fill(~ok,0).int())
        scores.append(z[1:])
        stop_logits.append(z[0])
        segs.append(seg+1)
    assert len(ids) == len(moves) > 0
    return dict(ids=torch.stack(ids), logits=torch.stack(scores),
                stop_logits=torch.stack(stop_logits), segment=torch.tensor(segs, dtype=torch.uint8))


@torch.no_grad()
def run(args):
    split = groups()
    config = args.config
    assert digest(config) == FROZEN_SHA
    manifest = json.loads((args.cache/'manifest.json').read_text())
    assert manifest['config_sha'] == FROZEN_SHA
    ref = json.loads((args.cache/'labels.json').read_text())
    model, db = Model('L'), train_images()
    coder = Coder(model)
    actor, opts, templates = load_policy(config,'G32',root=Path('.'))
    assert opts.world=='gradient' and opts.steps==32 and opts.max_passes==4 and opts.refresh==8
    root=args.out
    root.mkdir(exist_ok=True, parents=True)
    meta = dict(config_sha=FROZEN_SHA,labels_sha=digest(args.cache/'labels.json'),
                collector_sha=digest(__file__),torch=str(torch.__version__),device=str(DEVICE))
    if (root/'manifest.json').exists():
        assert json.loads((root/'manifest.json').read_text())==meta
    else:
        (root/'manifest.json').write_text(json.dumps(meta,indent=2))
    # Validation first. Fit never uses its labels.
    names = [n for g in ('val','fit') for n in split[g] if ref[n]['moves']]
    assert set(names).isdisjoint(split['hold'])
    print('G32',meta,len(names),flush=True)
    t0=time.monotonic()
    counts={'val':0,'fit':0}
    for i,name in enumerate(names):
        row=ref[name]
        group=row['group']
        assert name in split[group]
        folder=root/group
        folder.mkdir(exist_ok=True)
        file=folder/(Path(name).stem+'.pt')
        if file.exists():
            data=torch.load(file,map_location='cpu',weights_only=True)
            assert data['teacher_sha']==row['teacher_sha'] and data['name']==name
        else:
            s,z,h=prepare(model,db,name)
            base=coder.encode(s.q,z)
            assert sha(base)==row['original_sha']
            segments,path=[],[]
            with patch.object(response_codec,'plan',record_plan(segments)):
                packet,q,info=response_codec.encode_policy(model,coder,s,z,h,base,actor,opts,
                                                          templates=templates,path_log=path)
            actual=labels(info,path)
            assert all(row[k]==v for k,v in actual.items()),(name,actual,row['moves'])
            assert sha(packet)==row['teacher_sha'] and len(packet)==row['size']
            data=align(segments,path,row['moves'])
            data.update(name=name,teacher_sha=sha(packet))
            torch.save(data,file.with_suffix('.part'))
            file.with_suffix('.part').replace(file)
        assert len(row['moves'])==len(data['logits'])
        counts[group]+=len(data['logits'])
        if i<3 or (i+1)%20==0 or i+1==len(names):
            print(i+1,len(names),name,counts,round(time.monotonic()-t0,2),flush=True)
        if args.limit and i+1>=args.limit:
            return
    assert counts['fit']==sum(len(ref[n]['moves']) for n in split['fit'])
    (root/'complete.json').write_text(json.dumps(dict(**meta,moves=counts,images=len(names)),indent=2))
    print('COMPLETE',counts,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    run(p.parse_args())
