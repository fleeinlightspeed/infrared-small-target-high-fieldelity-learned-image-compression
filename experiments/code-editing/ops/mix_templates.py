"""Combine a learned derivative kernel and the original response kernel for diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def merge(a):
    info = json.loads((a.alternative.parent/'report.json').read_text())
    assert info['prior']==digest(a.initial) and info['weights']==digest(a.alternative)
    raw = torch.load(a.initial,weights_only=True,map_location='cpu')
    new = torch.load(a.alternative,weights_only=True,map_location='cpu')
    assert raw['std'].equal(new['std']) and set(raw['names'])<=set(new['names'])
    assert raw['mean'].shape==new['mean'].shape and torch.isfinite(new['mean']).all()
    a.out.mkdir(exist_ok=False)
    data = dict(names=new['names'],mean=raw['mean'],std=raw['std'],priority=new['mean'])
    torch.save(data,a.out/'mixed.pt')
    meta = dict(prior=info['prior'],alternative=info['weights'],combined=digest(a.out/'mixed.pt'))
    (a.out/'info.json').write_text(json.dumps(meta,indent=1))
    print(meta)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial',type=Path,default=Path('overnight-1227/impulse/impulses16.pt'))
    p.add_argument('--alternative',type=Path,default=Path('dynamic-1227/ridge/map.pt'))
    p.add_argument('--out',type=Path,required=True)
    merge(p.parse_args())
