"""CPU-only replay of all 32-step validation paths with the learned stop policy."""
import argparse
import json
from pathlib import Path
import torch
from markov import from_checkpoint
from targets import scene_input
from labels import digest


@torch.inference_mode()
def run(root):
    torch.set_num_threads(2)
    policy=from_checkpoint(root/'stop/chosen.pt')
    rows=json.loads((root/'valP_out/rows.json').read_text())
    labels=json.loads((root/'encoded/labels.json').read_text())
    checks=exact=moves=0
    for r in rows:
        if r['method']!='P_32':
            continue
        name=r['name']
        path=root/'encoded/val'/Path(name).with_suffix('.pt')
        assert labels[name]['group']=='val' and digest(path)==labels[name]['cache_sha']
        data=torch.load(path,weights_only=True,map_location='cpu')
        inp=scene_input({k:v[None] for k,v in data.items()},[0])
        q,history=policy.rollout(inp,32)
        path=[[int(a.index),int(a.delta)] for a in history if a.delta]
        expected=inp.q.contiguous().clone()
        for index,delta in path:
            expected.view(-1)[index]+=delta
        assert torch.equal(q,expected)
        assert len(path)==int((q!=inp.q).sum())<=32
        checks+=1
        exact+=int(path==r['action_list'])
        moves+=len(path)
    assert checks==16
    return dict(checked=checks,actions=moves,matched_cuda_paths=exact)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.root)))
