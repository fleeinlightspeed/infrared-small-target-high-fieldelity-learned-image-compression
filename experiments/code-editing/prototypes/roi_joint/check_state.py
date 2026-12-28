"""Test order invariance of the fitted student's next-action logits on actual prefixes."""
import argparse
import json
from pathlib import Path
import torch
from joint import from_checkpoint
from labels import digest
from targets import scene_input


@torch.inference_mode()
def run(root):
    torch.set_num_threads(2)
    net=from_checkpoint(root/'main/T2/chosen.pt')
    cache=root/'encoded'
    data=json.loads((cache/'labels.json').read_text())
    counts=dict(images=0,pairs=0,exact_states=0,exact_move_scores=0,exact_stop=0,
                changed_scores_when_flip=0,changed_argmax_when_flip=0)
    for name,row in data.items():
        if row['group']!='val':
            continue
        file=cache/'val'/Path(name).with_suffix('.pt')
        assert digest(file)==row['cache_sha']
        values={k:v[None] for k,v in torch.load(file,weights_only=True,map_location='cpu').items()}
        scene=net.prepare(scene_input(values,[0]))
        counts['images']+=1
        moves=row['moves']
        for t in range(2,len(moves)):
            q1=scene.q0.contiguous().clone()
            q2=scene.q0.contiguous().clone()
            for i,d in moves[:t]:
                q1.view(-1)[i]+=d
            for i,d in reversed(moves[:t]):
                q2.view(-1)[i]+=d
            assert q1.equal(q2)
            a=net.predict(scene,q1,32)
            b=net.predict(scene,q2,32)
            assert a.logits.equal(b.logits) and a.stop.equal(b.stop)
            counts['pairs']+=1
            counts['exact_states']+=int(q1.equal(q2))
            counts['exact_move_scores']+=int(a.logits.equal(b.logits))
            counts['exact_stop']+=int(a.stop.equal(b.stop))
            # Same time and locked positions, distinct current integer tensor.
            i,d=moves[t-1]
            q2.view(-1)[i]-=2*d
            c=net.predict(scene,q2,32)
            assert c.logits.isfinite().equal(a.logits.isfinite())
            counts['changed_scores_when_flip']+=int(not a.logits.equal(c.logits))
            counts['changed_argmax_when_flip']+=int(a.logits.argmax()!=c.logits.argmax())
    assert counts['images']==16 and counts['pairs']>0
    counts['weight_sha']=digest(root/'main/T2/chosen.pt')
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    data=run(args.root)
    print(data)
    args.out.write_text(json.dumps(data,indent=2))
