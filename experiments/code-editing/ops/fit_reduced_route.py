"""Freeze a budget table from development prediction scores, without ground truth."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from base import DEVICE, Model, sha
from dynamic_codec import make_scene, load_manifest
from pack import Coder
from policy_data import partitions, train_images
from reduced_proxy import load_proxy
from reduced_route import difficulty, route


@torch.no_grad()
def calibrate(a):
    out = a.out
    out.mkdir(exist_ok=False,parents=True)
    model,db = Model('L'),train_images()
    coder = Coder(model)
    maps = load_manifest(a.config,Path.cwd(),method='R4')['R4'][2][0]
    predict = load_proxy(a.proxy,DEVICE)
    split = partitions()
    names = split['train'][583:]+split['val']
    assert len(names)==80 and not set(names)&set(split['test'])
    scores = {}
    def forbidden(*args):
        raise AssertionError('Calibrating the routing table cannot use synthesis')
    handle = model.net.g_s.register_forward_pre_hook(forbidden)
    for name in names:
        scene = make_scene(model,coder,*db.read([name]),reuse=True)
        scores[name] = difficulty(scene,maps,predict)
    handle.remove()
    cuts = np.quantile(list(scores.values()),[.25,.5,.75]).tolist()
    options = [('Route25',cuts[2:],['L','R2']),
               ('Route50',cuts[1:],['L','S24','R4']),
               ('Route75',cuts[:2],['L','S24','R2']),
               ('RouteAll',cuts[1:],['S24','R2','R4'])]
    jobs = []
    for name,thresholds,branches in options:
        counts = [route(v,thresholds,branches) for v in scores.values()]
        print(name,thresholds,{k:counts.count(k) for k in branches},flush=True)
        jobs.append(dict(name=name,policy='R4',mode='route',thresholds=thresholds,
                         branches=branches,predictor=str(a.proxy),sha256=sha(a.proxy.read_bytes())))
    (out/'scores.json').write_text(json.dumps(scores,indent=2))
    (out/'route.json').write_text(json.dumps(jobs,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out','config','proxy'):
        p.add_argument('--'+key,required=True,type=Path)
    calibrate(p.parse_args())
