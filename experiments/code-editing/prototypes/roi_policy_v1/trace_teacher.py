"""Reproduce six full G32 training paths, also showing the unselected suffixes."""
import argparse
import json
from pathlib import Path
import torch

from collect_teacher import (digest, groups, Model, Coder, load_policy, train_images,
                             prepare, encode_policy, labels, FROZEN_SHA, sha)
from policy import regions

EXAMPLES = ['001146.png','000435.png','000546.png','001323.png','001071.png','000102.png']


@torch.no_grad()
def run(a):
    assert digest(a.config)==FROZEN_SHA
    actor, opts, templates = load_policy(a.config,'G32',root=Path('.'))
    model = Model('L')
    coder = Coder(model)
    db = train_images()
    data = json.loads((a.cache/'labels.json').read_text())
    fit = groups()['fit']
    out = []
    for name in EXAMPLES:
        assert name in fit and data[name]['group']=='fit'
        s,z,h = prepare(model,db,name)
        base = coder.encode(s.q,z)
        path = []
        packet,chosen,info = encode_policy(model,coder,s,z,h,base,actor,opts,
                                           templates=templates,path_log=path)
        lab = labels(info,path)
        assert all(data[name][k]==v for k,v in lab.items())
        assert sha(packet)==data[name]['teacher_sha'] and sha(base)==data[name]['original_sha']
        core, local = regions(s.core)
        q = s.q.contiguous().clone()
        kept = len(lab['moves'])
        moves = []
        for j, row in enumerate(path):
            index = row['position']
            delta = row['delta']
            old = int(q.view(-1)[index])
            q.view(-1)[index] += delta
            moves.append(dict(channel=index//256,cell=index%256,before=old,delta=delta,
                              segment=row['segment'],saving=row['saving'],kept=(j<kept)))
            if j+1==kept:
                assert q.equal(chosen)
        if not kept:
            assert s.q.equal(chosen)
        out.append(dict(name=name,core=core.flatten().nonzero().flatten().cpu().tolist(),
                        local=local.flatten().nonzero().flatten().cpu().tolist(),
                        edits=moves,kept=kept,reason=lab['reason'],stop=lab['stop'],
                        earlier=lab['earlier'],base=len(base),size=len(packet),
                        trial=info['trial_bytes'],sha=sha(packet)))
        print(name,len(moves),kept,lab['reason'],len(base),len(packet),flush=True)
    a.out.write_text(json.dumps(dict(config_sha=digest(a.config),source_sha=digest(__file__),
                                    labels_sha=digest(a.cache/'labels.json'),examples=out),
                                indent=1,allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
