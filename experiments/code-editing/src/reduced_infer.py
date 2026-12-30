"""Single-image FTIC-L encoding for a frozen set of reduced-synthesis methods."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from base import DEVICE, Model, now, sha
from dynamic_codec import correct, load_manifest, make_scene
from dynamic_graph import enable
from dynamic_infer import from_mask, read_pixels
from pack import Coder
from reduced_dynamic import correct_reduced


def estimator_path(override, root, relative, digest):
    """Resolve packaged Actor, residual or change weights by digest."""
    if override is not None:
        return Path(override)
    directory = Path(__file__).resolve().parents[1]/'weights'
    index = directory/'estimators.json'
    if index.exists():
        available = json.loads(index.read_text())
        if digest in available:
            return directory/available[digest]
    return Path(root)/relative


class Encoder:
    """Serial encoder. Caller supplies a binary detection mask, never ground truth."""
    def __init__(self, config, suite, method, root, *, fast=True, proxy=None, refiner=None):
        jobs = json.loads(Path(suite).read_text())
        selected = [j for j in jobs if j['name']==method]
        if len(selected)!=1:
            raise ValueError(f'Method must have a unique entry in {suite}: {method}')
        self.job = job = selected[0]
        policy = job['policy']
        triple = load_manifest(config,Path(root),method=policy)[policy]
        if 'actor' in job:
            from dynamic_policy import load_actor
            if job['mode']!='roi' or policy!='R4' or not job.get('actor_sha256'):
                raise ValueError('An explicit Actor requires an R4 ROI job with verified weights')
            path = estimator_path(None,root,job['actor'],job['actor_sha256'])
            if sha(path.read_bytes()) != job['actor_sha256']:
                raise ValueError('Unexpected block policy weights')
            triple = (load_actor(path,DEVICE),*triple[1:])
        self.fast = fast
        self.actor,self.opts,self.templates = enable(triple) if fast else triple
        if 'steps' in job:
            self.opts = replace(self.opts,steps=job['steps'])
        self.predictor = None
        if 'predictor' in job:
            from reduced_proxy import load_proxy
            file = estimator_path(proxy,root,job['predictor'],job['sha256'])
            if sha(file.read_bytes()) != job['sha256']:
                raise ValueError('Unexpected residual estimator weights')
            self.predictor = load_proxy(file,DEVICE)
        self.refiner = None
        if 'refiner' in job:
            from reduced_delta import load_delta
            file = estimator_path(refiner,root,job['refiner'],job['refiner_sha256'])
            if sha(file.read_bytes()) != job['refiner_sha256']:
                raise ValueError('Unexpected change estimator weights')
            self.refiner = load_delta(file,DEVICE)
        self.model = Model('L')
        self.coder = Coder(self.model)

    def omit_synthesis(self):
        """Discard the FTIC synthesis layers after loading a verified zero-call policy."""
        if self.job.get('mode')!='roi' or self.job.get('observation')!='zero':
            raise ValueError('Cannot omit synthesis outside a zero-call ROI job')
        if hasattr(self.model.net,'g_s'):
            del self.model.net.g_s
        return self

    @torch.no_grad()
    def compress(self, image, prediction):
        """Return an FLX1 frame and stats. No evaluation decoding in this method."""
        x = read_pixels(image)
        if x.shape != (1,3,256,256) or prediction.shape!=(256,256):
            raise ValueError('Only 256 x 256 images and binary detector masks are supported')
        core,box = from_mask(prediction)
        job = self.job
        t = now()
        scene = make_scene(self.model,self.coder,x,core,box,reuse=self.fast)
        args = self.model.net,self.coder,scene,self.actor,self.opts,self.templates
        if job['mode']=='roi':
            from reduced_roi import encode_roi
            packet,q,stats = encode_roi(*args,job=job,predictor=self.predictor,refiner=self.refiner)
        elif job['mode']=='route':
            from reduced_route import correct_routed
            packet,q,stats = correct_routed(*args,job=job,predictor=self.predictor)
        elif job['mode']=='margin':
            from reduced_prune import correct_pruned
            if self.refiner is None:
                raise ValueError('A change estimator is required for terminal margins')
            packet,q,stats = correct_pruned(*args,refiner=self.refiner,minimum=job.get('minimum'))
        elif job['mode'] in ('prune','blocks'):
            from reduced_prune import correct_pruned
            packet,q,stats = correct_pruned(*args,job=job if job['mode']=='blocks' else None)
        elif job['mode']=='original':
            packet,q,stats = correct(*args)
        else:
            packet,q,stats = correct_reduced(*args,mode=job['mode'],refresh=job.get('refresh',()),
                                            predictor=self.predictor,refiner=self.refiner,
                                            skip_below=job.get('skip_below'))
        elapsed = now()-t
        if len(packet)>len(scene.packet) or packet[:4]!=b'FLX1':
            raise RuntimeError('Invalid FTIC-L output')
        diff = (q-scene.state.q).abs()
        if diff.max()>1 or int(diff.sum())>self.opts.steps:
            raise RuntimeError('Edit budget exceeded')
        if job['mode']=='original':
            stats['measured_guard'] = stats['reason'] in ('accepted','quality','bytes')
        stats.update(method=job['name'],bytes=len(packet),baseline_bytes=len(scene.packet),
                     edits=int(diff.sum()),encode_ms=1000*elapsed,sha256=sha(packet))
        return packet,stats


def main():
    from PIL import Image
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('config','suite','root','image','prediction','out'):
        parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--method',required=True)
    parser.add_argument('--proxy',type=Path)
    parser.add_argument('--refiner',type=Path)
    parser.add_argument('--fast',action='store_true')
    parser.add_argument('--omit-synthesis',action='store_true',
                        help='Remove g_s after model loading for zero-call ROI jobs')
    a = parser.parse_args()
    with Image.open(a.prediction) as im:
        pred = np.array(im.convert('L'))
    encoder = Encoder(a.config,a.suite,a.method,a.root,fast=a.fast,proxy=a.proxy,refiner=a.refiner)
    if a.omit_synthesis:
        encoder.omit_synthesis()
    packet,info = encoder.compress(a.image.read_bytes(),pred)
    with a.out.open('xb') as f:
        f.write(packet)
    print(json.dumps(info,allow_nan=False))


if __name__ == '__main__':
    main()
