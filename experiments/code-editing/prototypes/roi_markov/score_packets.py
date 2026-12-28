"""Free-running student, packet-length guard, then offline measurement only."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import markov
import evaluate
from labels import digest


def run(args):
    args.out.mkdir(exist_ok=True,parents=True)
    hashes={name:digest(Path(__file__).with_name(name)) for name in ('markov.py','score_packets.py')}
    for variant in args.weights:
        file=variant.split('=',1)[1]
        import torch
        spec=torch.load(file,map_location='cpu',weights_only=True)['arch']
        if spec.get('kind')=='prefix':
            hashes['halt.py']=digest(Path(__file__).with_name('halt.py'))
            spec=spec['base']
        if spec.get('kind')=='guided':
            hashes['hints.py']=digest(Path(__file__).with_name('hints.py'))
        if spec.get('kind') in ('aligned','guided'):
            hashes['aligned.py']=digest(Path(__file__).with_name('aligned.py'))
    meta=args.out/'state_policy.json'
    if meta.exists():
        assert json.loads(meta.read_text())==hashes
    else:
        meta.write_text(json.dumps(hashes,indent=2))
    # Reuse the unchanged protocol, including the decoder-forbidden hook and
    # post-selection packet verification. Only the model factory differs.
    with patch.object(evaluate,'from_checkpoint',markov.from_checkpoint):
        evaluate.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',nargs='+',required=True)
    p.add_argument('--group',choices=['val','hold'],required=True)
    p.add_argument('--steps',type=int,nargs='+',default=[1,4,8,16,32])
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    run(p.parse_args())
