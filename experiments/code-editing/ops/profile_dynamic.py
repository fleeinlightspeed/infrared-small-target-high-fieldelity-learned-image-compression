"""Per-policy GPU memory and end-to-end timings on the historical every-eighth PNGs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
import zipfile
import zlib


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(a):
    import torch
    from check_dynamic_release import load
    c,_,_ = load(a.package)
    assert c.DEVICE=='cuda'
    meta = json.loads((a.reference/'config.json').read_text())
    assert meta['split']=='test' and meta['dy']==1 and len(meta['names'])==664
    entries = json.loads((a.reference/'rows.json').read_text())
    expected = {r['name']:r for r in entries if r['method']==a.one}
    assert list(expected)==meta['names']
    detector = c.detector(a.msh_cache)
    if a.one!='L':
        session = c.Encoder(config=a.package/'frozen.json',method=a.one,reuse=a.fast,graph=a.fast)
        codec = c.Coder(session.model)
        session.coders[256] = codec
    else:
        model = c.Model('L')
        codec = c.Coder(model)
    decode = codec.decode
    tips = json.loads(zlib.decompress((a.inputs/'prediction.z').read_bytes()))
    data = []
    names = meta['names'][::8]
    warm = meta['names'][1]
    assert len(names)==83 and warm not in names
    with torch.no_grad(),zipfile.ZipFile(a.inputs/'raw.zip') as raw:
        for n in [warm]+names:
            payload = raw.read(n)
            record = dict(name=n,method=a.one)
            def verify(*args,**kwargs):
                assert 'encode_allocated' not in record
                record.update(end=c.now(),encode_allocated=torch.cuda.max_memory_allocated(),
                              encode_reserved=torch.cuda.max_memory_reserved())
                return decode(*args,**kwargs)
            torch.cuda.reset_peak_memory_stats()
            with patch.object(codec,'decode',verify):
                t = c.now()
                x = c.read_pixels(payload)
                loaded = c.now()
                core,box = c.predict(detector,x)
                ready = c.now()
                if a.one=='L':
                    q,z = model.enc(x,box)
                    packet = codec.encode(q.round(),z.round())
                    u,v,rec,dy,idx = codec.decode(packet)
                    assert torch.equal(q.round(),u) and torch.equal(z.round(),v)
                    assert dy==1 and idx==0
                    lum = sha(c.luma(rec)[0].contiguous().cpu().numpy().tobytes())
                    del u,v,rec,q,z
                else:
                    packet,info = c.encode(session.model,codec,x,core,box,session.policy,reuse=a.fast)
                    lum = info['luma_sha256']
                finish = c.now()
                record.update(full_allocated=torch.cuda.max_memory_allocated(),
                              full_reserved=torch.cuda.max_memory_reserved())
            end = record.pop('end')
            assert sorted(tips[n])==core.flatten().nonzero(as_tuple=True)[0].cpu().tolist()
            assert sha(packet)==expected[n]['sha'] and lum==expected[n]['luma_sha']
            record.update(sha=sha(packet),read_ms=1000*(loaded-t),predict_ms=1000*(ready-loaded),
                          encode_ms=1000*(end-ready),total_ms=1000*(end-t),check_ms=1000*(finish-end))
            del x,core,box
            if n==warm:
                first = record
                steady = torch.cuda.memory_allocated()
            else:
                data.append(record)
    tag = a.one+('_fast' if a.fast else '_default')
    stats = dict(method=a.one,fast=a.fast,pid=os.getpid(),environment=c.current(),records=data,
                 release=sha((a.package/'SHA256SUMS').read_bytes()),reference=meta['config_sha256'],
                 script=sha(Path(__file__).read_bytes()),warmup=first,steady=steady)
    (a.out/(tag+'.json')).write_text(json.dumps(stats,allow_nan=False,indent=1))
    print(tag,len(data),round(sum(r['total_ms'] for r in data)/len(data),2),
          'ms',round(max(r['encode_allocated'] for r in data)/2**20,1),'MiB',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('package','reference','msh-cache','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--methods',nargs='+',required=True)
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--one')
    p.add_argument('--fast',action='store_true')
    a = p.parse_args()
    if a.one:
        run(a)
    else:
        a.out.mkdir(exist_ok=True)
        for name in ['L',*a.methods]:
            for fast in ([False] if name=='L' else [False,True]):
                dest = a.out/(name+('_fast' if fast else '_default')+'.json')
                if not dest.exists():
                    cmd = [sys.executable,'-u',__file__,*sys.argv[1:],'--one',name]
                    subprocess.run(cmd+(['--fast'] if fast else []),check=True)
