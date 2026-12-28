"""One-image FTIC-L encoder and decoder for the learned integer policy."""
import argparse
import io
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label
import torch
import torch.nn.functional as F

import base
from base import DEVICE, HERE, Model, now, sha
from codec_env import current
from dynamic_geometry import NativeCoder
from pack import Coder, DS
from search import luma


def read_pixels(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if image.mode not in ('L','RGB') or image.size not in ((256,256),(512,512)):
            raise ValueError('Use a 256 or 512 square RGB or 8-bit grayscale image')
        rgb = np.array(image.convert('RGB'))
    return torch.from_numpy(rgb).to(DEVICE).float().permute(2,0,1).contiguous()[None]/255.


def expand(s,side):
    center = (s.start+s.stop)*.5
    radius = max(8,.75*(s.stop-s.start))
    return slice(max(0,int(np.floor(center-radius))),min(side,int(np.ceil(center+radius))))


def from_mask(core):
    if core.shape not in ((256,256),(512,512)):
        raise ValueError('Expected a square binary mask')
    if not set(np.unique(core)).issubset({0,1,255}):
        raise ValueError('Use a binary prediction with white foreground')
    core = core>0
    box = np.zeros_like(core)
    for y,x in find_objects(label(core,np.ones((3,3)))[0]):
        box[expand(y,len(core)),expand(x,len(core))] = True
    return tuple(torch.from_numpy(v).to(DEVICE).float()[None,None] for v in (core,box))


def detector(cache):
    sys.path.insert(0,str(HERE/'ops'))
    from live_response import load_msh
    return load_msh(cache,base,base.torch_data)


@torch.no_grad()
def predict(model,x):
    mean = torch.tensor([.485,.456,.406])[None,:,None,None]
    std = torch.tensor([.229,.224,.225])[None,:,None,None]
    logits = model((x.cpu()-mean)/std,True)[1]
    if not logits.isfinite().all():
        raise ValueError('MSHNet returned an invalid prediction')
    prob = F.interpolate(logits,x.shape[-2:],mode='bilinear',align_corners=False).sigmoid()
    return from_mask((prob[0,0]>.5).numpy())


@torch.no_grad()
def encode(model,coder,x,core,box,policy,dy=1.,trace=None,*,reuse=False):
    from dynamic_codec import correct, make_scene
    if x.shape[-2:]!=core.shape[-2:] or core.shape!=box.shape or len(core)!=1:
        raise ValueError('Source and prediction dimensions differ')
    actor,options,templates = policy
    begin = now()
    scene = make_scene(model,coder,x,core,box,dy,reuse=reuse)
    packet,q,info = correct(model.net,coder,scene,actor,options,templates,log=trace)
    info.update(encode_ms=1000*(now()-begin),baseline_bytes=len(scene.packet),bytes=len(packet),
                steps=options.steps,integer_edits=int(q.ne(scene.state.q).sum()),sha256=sha(packet),
                dy=scene.dy,side=x.size(-1),bpp=len(packet)*8/(x.size(-1)**2))
    assert len(packet)<=len(scene.packet) and info['integer_edits']<=options.steps
    assert (q-scene.state.q).abs().max()<=1
    # A read-back check, outside the timed encoding path, has no influence on selection.
    y,z,rec,step,idx = coder.decode(packet)
    if not (step==scene.dy and idx==0 and y.equal(q) and z.equal(scene.r)):
        raise ArithmeticError('Decoded latent indices differ from the chosen indices')
    info.update(luma_sha256=sha(luma(rec)[0].contiguous().cpu().numpy().tobytes()))
    return packet,info


class Encoder:
    """Serial session. Reuse frozen weights, never reuse a frame's state on another image."""

    def __init__(self,config=HERE/'frozen.json',method=None,steps=None,*,root=None,msh_cache=None,
                 graph=False,reuse=False):
        from dynamic_codec import load_manifest
        config = Path(config)
        self.method = method or json.loads(config.read_text())[0]['name']
        self.policy = load_manifest(config,root or config.parent,self.method,steps)[self.method]
        if graph:
            if DEVICE!='cuda':
                raise ValueError('CUDA Graph mode requires CUDA')
            from dynamic_graph import enable
            self.policy = enable(self.policy)
        self.reuse = reuse
        self.detector = detector(Path(msh_cache)) if msh_cache is not None else None
        self.model = Model('L')
        self.coders = {}

    @torch.no_grad()
    def compress(self,raw,prediction=None,*,dy=1.,steps=None,trace=None):
        from dataclasses import replace
        x = read_pixels(raw)
        side = x.size(-1)
        if side not in self.coders:
            self.coders[side] = (NativeCoder if side==512 else Coder)(self.model)
        if prediction is not None:
            with Image.open(io.BytesIO(prediction)) as im:
                if im.size!=(side,side) or im.mode not in ('1','L'):
                    raise ValueError('Expected a matching binary mask')
                core,box = from_mask(np.array(im.convert('L')))
        elif self.detector is not None:
            core,box = predict(self.detector,x)
        else:
            raise ValueError('Supply a binary prediction or configure MSHNet')
        actor,opts,templates = self.policy
        if steps is not None:
            opts = replace(opts,steps=steps)
        return encode(self.model,self.coders[side],x,core,box,(actor,opts,templates),
                      dy,trace,reuse=self.reuse)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        f.write(value)


def one(a):
    session = Encoder(a.config,a.method,a.steps,root=a.root,msh_cache=a.msh_cache,reuse=a.reuse)
    method = session.method
    trace = [] if a.trace else None
    packet,info = session.compress(a.image.read_bytes(),a.prediction.read_bytes() if a.prediction else None,
                                   dy=a.dy,trace=trace)
    if a.trace:
        write(a.trace,json.dumps(dict(method=method,info=info,trace=trace),allow_nan=False,indent=2).encode())
    write(a.out,packet)
    print(json.dumps(dict(method=method,**info,environment=current()),allow_nan=False))


@torch.no_grad()
def decode(a):
    frame = a.packet.read_bytes()
    if frame[:4] not in (b'FLX1',b'CEL1'):
        raise ValueError('Expected an FTIC-L file')
    off = 4+(DS.size if frame[:4]==b'CEL1' else 0)
    shape = struct.unpack_from('>4I',frame,off)
    if shape not in ((256,256,4,4),(512,512,8,8)):
        raise ValueError('Unrecognized FTIC-L dimensions')
    coder = (Coder if shape[0]==256 else NativeCoder)(Model('L'))
    q,z,rec,dy,idx = coder.decode(frame)
    if coder.encode(q,z,dy,idx,explicit=frame[:4]==b'CEL1')!=frame:
        raise ArithmeticError('Round trip failed, check the FTIC weights and the entropy-coding environment')
    y = luma(rec)[0].contiguous().cpu().numpy()
    buf = io.BytesIO()
    Image.fromarray(np.rint(y).clip(0,255).astype(np.uint8)).save(buf,format='PNG')
    write(a.out,buf.getvalue())
    if a.float_out:
        buf = io.BytesIO()
        np.save(buf,y,allow_pickle=False)
        write(a.float_out,buf.getvalue())
    print(json.dumps(dict(bytes=len(frame),dy=dy,integer_roundtrip=True,sha256=sha(frame),
                          luma_sha256=sha(y.tobytes()),side=shape[0])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest='action',required=True)
    enc = cmds.add_parser('encode')
    enc.add_argument('--config',type=Path,default=HERE/'frozen.json')
    enc.add_argument('--method')
    enc.add_argument('--root',type=Path)
    enc.add_argument('--image',type=Path,required=True)
    source = enc.add_mutually_exclusive_group(required=True)
    source.add_argument('--prediction',type=Path)
    source.add_argument('--msh-cache',type=Path)
    enc.add_argument('--steps',type=int,choices=range(33))
    enc.add_argument('--dy',type=float,default=1.)
    enc.add_argument('--trace',type=Path)
    enc.add_argument('--reuse',action='store_true',help='Reuse the hyper stream and checked contexts')
    enc.add_argument('--out',type=Path,required=True)
    dec = cmds.add_parser('decode')
    dec.add_argument('--packet',type=Path,required=True)
    dec.add_argument('--out',type=Path,required=True)
    dec.add_argument('--float-out',type=Path)
    args = p.parse_args()
    outputs = [v for k,v in vars(args).items() if k in ('out','trace','float_out') and v]
    if any(p.exists() for p in outputs) or len(set(p.resolve() for p in outputs))!=len(outputs):
        raise FileExistsError('Choose distinct, new output paths')
    (one if args.action=='encode' else decode)(args)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    main()
