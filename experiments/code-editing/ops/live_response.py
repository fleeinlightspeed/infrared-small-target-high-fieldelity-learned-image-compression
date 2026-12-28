"""Run FTIC-L directly from one PNG with on-demand MSHNet, or time the frozen release.

This supplement uses the unmodified ftic-policy directory and project MSHNet
weights. Warm timings start from PNG bytes in memory and stop at the complete
FLX1 packet. Side-by-side checks run after the timed section. No ground truth.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import zipfile
import zlib

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label
import torch
from torch.nn import functional as F

SOURCE = '2cb87bbc2c8cd6d7053df9ffb4c0ea7f01acf65c4d1750dd93ac639a94e44c0e'
WEIGHT = '16df487cba46577d8ace25e6a114e9310e86040ee79337a03fafeb83ccf6a0fa'
METHODS = ['L','C16','C32','G32']


def load_release(folder):
    root = folder.resolve()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split('  ',1)
        file = (root/name).resolve()
        assert file.is_relative_to(root) and hashlib.sha256(file.read_bytes()).hexdigest()==digest
    sys.path.insert(0,str(root/'src'))
    import response_infer as codec
    from base import torch_data
    from codec_env import current
    for module in ('response_infer','base','search_student','pack','template_world','response_codec'):
        assert Path(sys.modules[module].__file__).resolve().parent==root/'src',module
    return codec,current,torch_data


def load_msh(cache,codec,torch_data):
    source = cache/'MSHNet.py'
    if not source.exists():
        source = cache/'MSHNet/model/MSHNet.py'
    assert codec.sha(source.read_bytes())==SOURCE
    spec = importlib.util.spec_from_file_location('frozen_msh',source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,
                                           type(np.dtype('float64')),type(np.dtype('float32'))]):
        ck = torch_data(cache/'NUDT.pt',WEIGHT)
    model = module.MSHNet(3)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in ck.get('state_dict',ck).items()},strict=True)
    return model.eval().requires_grad_(False)


def image_tensor(raw,device='cpu'):
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode not in ('L','RGB') or im.size!=(256,256):
            raise ValueError('Expected a 256x256, 8-bit gray or RGB source')
        array = np.array(im.convert('RGB'))
    # Match the cached evaluator's device and order of arithmetic before rounding.
    return torch.from_numpy(array).to(device).float().permute(2,0,1).contiguous()[None]/255.


def mask_and_box(logits,span):
    prob = F.interpolate(logits,(256,256),mode='bilinear',align_corners=False).sigmoid()
    assert prob.shape==(1,1,256,256) and prob.isfinite().all()
    core = (prob>.5).float()
    box = torch.zeros_like(core)
    for y,x in find_objects(label(core[0,0].numpy(),np.ones((3,3)))[0]):
        box[:,:,span(y),span(x)] = 1
    return core,box


class Encoder:
    def __init__(self,a):
        codec,self.environment,read_weights = load_release(a.package)
        self.codec = codec
        self.detector = load_msh(a.msh_cache,codec,read_weights)
        self.mean = torch.tensor([.485,.456,.406])[None,:,None,None]
        self.std = torch.tensor([.229,.224,.225])[None,:,None,None]
        self.model = codec.Model('L')
        self.coder = codec.Coder(self.model)
        self.spec = a.package/'frozen.json'
        methods = METHODS if a.run else [a.method]
        self.policies = {key:codec.load_policy(self.spec,key,steps=a.steps) for key in methods if key!='L'}

    @torch.no_grad()
    def one(self,raw,key):
        c = self.codec
        start = c.now()
        x = image_tensor(raw,c.DEVICE)
        loaded = c.now()
        logits = self.detector((x.cpu()-self.mean)/self.std,True)[1]
        core,box = mask_and_box(logits,c.span)
        detected = c.now()
        mask,roi = [v.to(c.DEVICE) for v in (core,box)]
        ready = c.now()
        if key=='L':
            y,z = self.model.enc(x,roi)
            q,r = y.round(),z.round()
            packet = self.coder.encode(q,r)
            info = dict(seconds=c.now()-ready,baseline_bytes=len(packet),edits=0,steps=0)
            c.check_frame(self.coder,packet,q,r,info)
        else:
            packet,info = c.encode(self.model,self.coder,x,mask,roi,*self.policies[key])
        # encode() also decodes the packet for verification, outside this timer.
        # Only its own synchronized pre-verification duration belongs in the sum.
        row = dict(method=key,edits=info['edits'],limit=info['steps'],size=len(packet),
                   baseline_bytes=info['baseline_bytes'],sha=c.sha(packet),
                   read_ms=1000*(loaded-start),msh_ms=1000*(detected-loaded),
                   transfer_ms=1000*(ready-detected),encode_ms=1000*info['seconds'],
                   total_ms=1000*(ready-start+info['seconds']),
                   decode_ms=1000*info['decode_seconds'])
        return packet,core,row


def benchmark(a,encoder):
    db = json.loads((a.run/'config.json').read_text())
    assert len(db['names'])==664 and db['split']=='test'
    c = encoder.codec
    assert db['config_sha256']==c.sha(encoder.spec.read_bytes())
    names = db['names'][::8]
    if a.count:
        assert 0<a.count<=len(names)
        names = names[:a.count]
    # The cache is for post-encoding verification only.
    expected = json.loads(zlib.decompress((a.inputs/'prediction.z').read_bytes()))
    rows,stats = [],{}
    with zipfile.ZipFile(a.inputs/'raw.zip') as raw:
        warmup = db['names'][1]
        for method in METHODS:
            encoder.one(raw.read(warmup),method)
        if c.DEVICE=='cuda':
            torch.cuda.reset_peak_memory_stats()
        for i,name in enumerate(names):
            image = raw.read(name)
            offset = i%len(METHODS)
            for key in METHODS[offset:]+METHODS[:offset]:
                packet,core,row = encoder.one(image,key)
                positions = np.flatnonzero(core.numpy())
                different = np.setxor1d(positions,np.asarray(expected[name],dtype=np.int64))
                file = a.run/'frames'/(Path(name).stem+'_'+key+'.flx')
                rows.append(dict(name=name,**row,mask_diff=len(different),
                                 identical=(file.read_bytes()==packet)))
            if i==0 or (i+1)%8==0 or i+1==len(names):
                print(i+1,len(names),name,'mismatches',sum(not r['identical'] for r in rows),flush=True)
    for key in METHODS:
        data = [r for r in rows if r['method']==key]
        item = dict(count=len(data),changed_masks=sum(r['mask_diff']>0 for r in data),
                    changed_packets=sum(not r['identical'] for r in data))
        for label in ('read','msh','transfer','encode','total','decode'):
            values = [r[label+'_ms'] for r in data]
            item[label+'_ms'] = dict(mean=float(np.mean(values)),median=float(np.median(values)),
                                      p95=float(np.percentile(values,95)))
        stats[key] = item
    meta = dict(environment=encoder.environment(),config=db['config_sha256'],
                msh_source=SOURCE,msh_weights=WEIGHT,detector_device='cpu',stride=8,warmup=warmup,
                methods=stats,sha=c.sha(Path(__file__).read_bytes()),
                package_index=c.sha((a.package/'SHA256SUMS').read_bytes()))
    if c.DEVICE=='cuda':
        meta.update(peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'live.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    with (a.out/'live.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for k,v in stats.items():
        print(k,v['total_ms'],v['changed_masks'],v['changed_packets'],flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,default=Path(__file__).resolve().parents[1],
                   help='ftic-policy directory. Defaults to the parent of ops/')
    p.add_argument('--msh-cache',type=Path,required=True,help='Local folder holding MSHNet.py and NUDT.pt')
    p.add_argument('--out',type=Path,required=True,help='New single .flx file or new benchmark directory')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--image',type=Path)
    g.add_argument('--run',type=Path,help='Frozen test_final directory for benchmark mode')
    p.add_argument('--method',choices=METHODS,default='C16')
    p.add_argument('--steps',type=int,choices=range(33))
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--count',type=int)
    a = p.parse_args()
    if a.run and a.steps is not None:
        p.error('Benchmark uses only frozen step budgets')
    if a.image and (a.count is not None or (a.method=='L' and a.steps)):
        p.error('Single-image mode uses one input and no edits to L')
    if a.out.exists():
        p.error('Specify a new output file or directory')
    encoder = Encoder(a)
    if a.run:
        benchmark(a,encoder)
    else:
        packet,_,info = encoder.one(a.image.read_bytes(),a.method)
        with a.out.open('xb') as f:
            f.write(packet)
        print(json.dumps(info,allow_nan=False))


if __name__=='__main__':
    main()
