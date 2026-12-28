"""Run a packaged encoder on original pixels and compare packets to a frozen evaluation.

No GT archive, training bank or teacher checkpoint is required by this check.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile
import zlib

import torch


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def load(package):
    folder = package.resolve()
    sums = (folder/'SHA256SUMS').read_text().splitlines()
    for line in sums:
        digest,name = line.split('  ',1)
        file = (folder/name).resolve()
        assert file.is_relative_to(folder) and sha(file.read_bytes())==digest
    sys.path.insert(0,str(folder/'src'))
    import dynamic_infer as codec
    from dynamic_codec import load_manifest
    from dynamic_graph import enable
    for module in ('dynamic_infer','base','dynamic_codec','dynamic_rounds','dynamic_policy',
                   'dynamic_extend','dynamic_geometry','dynamic_graph','dynamic_spatial','pack'):
        assert Path(sys.modules[module].__file__).resolve().parent==folder/'src'
    return codec,load_manifest,enable


@torch.no_grad()
def run(a):
    start = time.monotonic()
    codec,load_manifest,enable = load(a.package)
    config = a.package/'frozen.json'
    meta = read(a.reference/'config.json')
    ref = {(r['name'],r['method']):r for r in read(a.reference/'rows.json')}
    by_key = {k['name']:k for k in meta['config']}
    assert all(r==by_key[r['name']] for r in read(config) if r['name'] in a.methods)
    mode = meta['split']
    assert mode in ('test','val','hold','native2','IRSTD-1K','SIRST')
    native = mode in ('native2','IRSTD-1K','SIRST')
    if native:
        folder = a.inputs/'native' if mode!='SIRST' else a.external/'SIRST'
        raw = zipfile.ZipFile(folder/'raw.zip')
        indices = {n:r['indices'] for n,r in read(folder/'hints.json').items()}
    else:
        test = mode=='test'
        raw = zipfile.ZipFile(a.inputs/('raw.zip' if test else 'correction/train.zip'))
        indices = json.loads(zlib.decompress((a.inputs/('prediction.z' if test else
                                 'correction/train_predictions.z')).read_bytes()))
    detector = codec.detector(a.msh_cache)
    model = codec.Model('L')
    coder = codec.NativeCoder(model) if native else codec.Coder(model)
    policies = {method:load_manifest(config,a.package,method)[method] for method in a.methods}
    if a.graph:
        policies = {k:enable(v) for k,v in policies.items()}
    a.out.mkdir(exist_ok=False)
    names = meta['names'][:a.count]
    assert len(names)>0
    data = []
    warm = names[:a.warmup]
    for i,name in enumerate(warm+names):
        t = codec.now()
        x = codec.read_pixels(raw.read(name))
        loaded = codec.now()
        core,box = codec.predict(detector,x)
        predicted = codec.now()
        found = core.flatten().nonzero(as_tuple=True)[0].cpu().tolist()
        assert found==sorted(indices[name]),name
        position = i%len(a.methods)
        for key in a.methods[position:]+a.methods[:position]:
            packet,info = codec.encode(model,coder,x,core,box,policies[key],meta['dy'],reuse=a.reuse)
            expected = ref[name,key]
            assert packet==(a.reference/'frames'/(Path(name).stem+'_'+key+'.flx')).read_bytes()
            assert (info['sha256'],info['luma_sha256'],info['integer_edits'])==(
                    expected['sha'],expected['luma_sha'],expected['edits'])
            assert info['baseline_bytes']==ref[name,'L']['size']
            assert info['actor_calls']==expected['actor_calls']
            if i>=len(warm):
                data.append(dict(name=name,method=key,size=len(packet),sha=info['sha256'],
                                 luma=info['luma_sha256'],pixels=len(found),edits=info['integer_edits'],
                                 read_ms=1000*(loaded-t),predict_ms=1000*(predicted-loaded),
                                 encode_ms=info['encode_ms'],total_ms=1000*(predicted-t)+info['encode_ms']))
        if i==0 or (i+1)%32==0:
            print(i+1,len(names)+len(warm),name,round(time.monotonic()-start,2),flush=True)
    with (a.out/'timings.csv').open('x',newline='') as f:
        w = csv.DictWriter(f,data[0])
        w.writeheader()
        w.writerows(data)
    log = dict(split=mode,names=names,warm=warm,methods=a.methods,reuse=a.reuse,graph=a.graph,
               environment=codec.current(),script=sha(Path(__file__).read_bytes()),dy=meta['dy'],
               release=sha((a.package/'SHA256SUMS').read_bytes()),reference=meta['config_sha256'],
               seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    (a.out/'summary.json').write_text(json.dumps(log,allow_nan=False,indent=1))
    print('Verified',len(names),'predictions and',len(data),'encoded files',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('package','reference','msh-cache','out'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--external',type=Path,default=Path('dynamic-1227/crossprep'))
    p.add_argument('--methods',nargs='+',required=True)
    p.add_argument('--count',type=int)
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--graph',action='store_true')
    run(p.parse_args())
