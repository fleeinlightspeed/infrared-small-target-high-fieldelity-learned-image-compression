"""Write a standard 256x256 FTIC-L stream using a frozen encoder-only edit policy.

Paths in a released manifest are relative to the manifest directory. Source
experiment paths can also be resolved relative to an explicit --root.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label
import torch

from base import DEVICE, Images, Model, now, sha, span
from pack import Coder
from policy_metrics import check_frame
from response_codec import Options, encode_policy, load_actor
from search_student import State
from template_world import load_templates


def load_policy(path, method, root=None, steps=None):
    spec = json.loads(path.read_text())
    entries = spec['config'] if isinstance(spec,dict) else spec
    selected = [entry for entry in entries if entry['name']==method]
    if len(selected)!=1:
        raise ValueError(f'Select one of {[entry["name"] for entry in entries]}')
    entry = selected[0]
    opts = Options(**entry['config'])
    if steps is not None:
        opts = replace(opts,steps=steps)
    files = {}
    for key in ('weights','templates','world_weights'):
        if entry.get(key):
            file = (root or path.parent)/entry[key]
            if entry.get(key+'_sha256') and sha(file.read_bytes())!=entry[key+'_sha256']:
                raise ValueError(f'Mismatch in {key} checksum')
            files[key] = file
    if 'world_weights' in files and 'templates' not in files:
        raise ValueError('Missing channel templates')
    templates = (load_templates(files['templates'],files.get('world_weights'),DEVICE)
                 if 'templates' in files else None)
    return load_actor(files.get('weights'),DEVICE),opts,templates


def read_one(image, prediction):
    with Image.open(image) as im:
        if im.mode not in ('L','RGB') or im.size!=(256,256):
            raise ValueError('Expected a 256x256, 8-bit RGB or grayscale source')
        raw = np.asarray(im.convert('RGB'),dtype=np.uint8).copy()
    with Image.open(prediction) as im:
        if im.mode not in ('1','L') or im.size!=(256,256):
            raise ValueError('Expected a same-size predicted binary mask')
        core = np.asarray(im.convert('L'))
        if not set(np.unique(core)).issubset({0,1,255}):
            raise ValueError('Predicted mask must use zero and 1 or 255')
        core = core>0
    box = np.zeros_like(core)
    for i,j in find_objects(label(core,np.ones((3,3)))[0]):
        box[span(i),span(j)] = True
    x = torch.from_numpy(raw).to(DEVICE).float().permute(2,0,1).contiguous()[None]/255.
    c,b = [torch.from_numpy(t).to(DEVICE).float()[None,None] for t in (core,box)]
    return x,c,b


@torch.no_grad()
def encode(model,coder,x,core,box,actor,options,templates):
    start = now()
    y,z = model.enc(x,box)
    q,r = y.round(),z.round()
    base = coder.encode(q,r)
    net = model.net
    zh = r+model.med
    h = torch.cat((net.h_mean_s(zh),net.h_scale_s(zh)),dim=1)
    mu,sd,_ = net.tca(h,q)
    state = State(y,q,mu,sd,x,core,box)
    packet,edited,info = encode_policy(model,coder,state,r,h,base,actor,options,
                                        templates=templates)
    info.update(seconds=now()-start,baseline_bytes=len(base),size=len(packet),sha=sha(packet),
                edits=int((edited!=q).sum()),steps=options.steps,world=options.world)
    assert len(packet)<=len(base) and info['edits']<=options.steps
    check_frame(coder,packet,edited,r,info)
    return packet,info


def main(a):
    policy = load_policy(a.config,a.method,a.root,a.steps)
    if a.name is not None:
        if a.prediction:
            raise ValueError('A cached image already has its original MSHNet prediction')
        db = Images()
        if a.name not in db.cores:
            raise ValueError('Unknown dataset image')
        x,c,b = db.read([a.name])
    else:
        if not a.prediction:
            raise ValueError('Supply an encoder-side predicted mask with --prediction')
        x,c,b = read_one(a.image,a.prediction)
    model = Model('L')
    coder = Coder(model)
    packet,stats = encode(model,coder,x,c,b,*policy)
    with a.out.open('xb') as f:
        f.write(packet)
    print(json.dumps(dict(method=a.method,**stats),allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--method',required=True)
    p.add_argument('--root',type=Path)
    p.add_argument('--steps',type=int,choices=range(33))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--name',help='File name with a cached MSHNet prediction')
    group.add_argument('--image',type=Path,help='8-bit, 256x256 image')
    p.add_argument('--prediction',type=Path,help='Binary prediction for a custom source')
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
