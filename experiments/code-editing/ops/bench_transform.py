"""Paired encoder-side transform replay. No target or other annotations are read.

Standalone input, byte cap, standard decoder and check boundaries are identical.
The smoke run uses validation/training images, with a cached binary prediction.
The formal speed test includes PNG loading and live CPU MSHNet for both paths.
"""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import zipfile

import torch

from check_dynamic_release import load, read, sha
from stepcheck_dynamic import inputs


def get_extension(package):
    # The original package and its assertions stay byte-identical.
    codec,_,_ = load(package)
    module = Path(__file__).resolve().parents[1]/'src/dynamic_backbone.py'
    spec = importlib.util.spec_from_file_location('dynamic_backbone',module)
    fast = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fast)
    assert fast.Encoder is codec.Encoder
    return codec,fast,sha(module.read_bytes())


def capture(c,session,raw,pred,steps,side):
    decoder = session.coders[side]
    original = decoder.decode
    # ReplayedEncoder proxies an unmodified Coder or NativeCoder for readback.
    assert type(original.__self__) is (c.Coder if side==256 else c.NativeCoder)
    measurement = {}
    def decode(*args,**kwargs):
        assert not measurement
        measurement.update(end=c.now(),allocated=torch.cuda.max_memory_allocated(),
                           reserved=torch.cuda.max_memory_reserved())
        return original(*args,**kwargs)
    torch.cuda.reset_peak_memory_stats()
    with patch.object(decoder,'decode',decode):
        start = c.now()
        packet,info = session.compress(raw,pred,steps=steps)
        finish = c.now()
    end = measurement.pop('end')
    ms = 1000*(end-start)
    measurement.update(total_ms=ms,verify_ms=1000*(finish-end),encode_ms=info.pop('encode_ms'))
    assert 0<measurement['encode_ms']<=ms and len(packet)==info['bytes']<=info['baseline_bytes']
    assert sha(packet)==info['sha256']
    return packet,info,measurement


def validate(ref,key,name,info):
    if (key,name) not in ref:
        return
    saved = ref[key,name]
    for dst,src in [('sha256','sha'),('luma_sha256','luma_sha'),('integer_edits','edits'),('bytes','size')]:
        assert info[dst]==saved[src],(name,key,dst,info[dst],saved[src])
    assert info['baseline_bytes']==ref['L',name]['size']
    if key!='L':
        assert all(info[k]==saved[k] for k in ('actor_calls','planned','attempted','reason','decisions'))


@torch.no_grad()
def run(a):
    c,fast,ext = get_extension(a.package)
    config = a.package/'frozen.json'
    meta = read(a.reference/'config.json')
    src = {Path(p).name:sha(Path(p).read_bytes()) for p in
           (__file__,sys.modules['check_dynamic_release'].__file__,sys.modules['stepcheck_dynamic'].__file__)}
    src.update({'dynamic_backbone.py':ext})
    test = meta['split']=='test'
    assert meta['split'] in ('test','val') and meta['dy']==1 and not meta['shared']
    assert len(meta['names'])==(664 if test else 3)
    assert all(entry in meta['config'] for entry in read(config))
    base = {(r['method'],r['name']):r for r in read(a.reference/'rows.json')}
    if test:
        assert a.msh_cache and a.native is None
        raw = zipfile.ZipFile(a.inputs/'raw.zip')
        def data(name):
            return raw.read(name),None
    else:
        native = read(a.native/'config.json')
        assert native['split']=='native2' and len(native['names'])==2
        def data(name):
            size = 512 if name in native['names'] else 256
            return inputs(a.inputs,size,name)[:2]
        base.update({('L',r['name']):r for r in read(a.native/'rows.json') if r['method']=='L'})
    a.out.mkdir(exist_ok=True)
    book = dict(split=meta['split'],reference=meta['config_sha256'],source=src,
                release=sha((a.package/'SHA256SUMS').read_bytes()),environment=c.current())
    ledger = a.out/'source.json'
    if ledger.exists():
        assert read(ledger)==book
    else:
        ledger.write_text(json.dumps(book,indent=1))
    start = time.monotonic()
    for key in a.methods:
        dest = a.out/(key+'.json')
        if dest.exists():
            assert read(dest)['method']==key
            continue
        tag = 'S24' if key=='L' else key
        steps = 0 if key=='L' else None
        if test:
            names = meta['names'][::1 if key=='S24' else 8]
            warm = [meta['names'][1]]
        else:
            warm = []
            # Alternate spatial dimensions and repeat the initial input at the end.
            names = [meta['names'][0],native['names'][0],meta['names'][1],
                     native['names'][1],meta['names'][2],meta['names'][0]]
        sessions = {'actor':c.Encoder(config,tag,reuse=True,graph=True,msh_cache=a.msh_cache),
                    'transforms':fast.ReplayedEncoder(config,tag,msh_cache=a.msh_cache)}
        standard = sessions['actor']
        standard.coders.update({256:c.Coder(standard.model),512:c.NativeCoder(standard.model)})
        records = []
        for i,name in enumerate(warm+names):
            image,pred = data(name)
            side = 256 if test or name in meta['names'] else 512
            paths = list(sessions)
            if i%2:
                paths.reverse()
            expected = None
            row = dict(name=name,side=side,warm=i<len(warm),first=paths[0])
            for path in paths:
                packet,info,stats = capture(c,sessions[path],image,pred,steps,side)
                validate(base,key,name,info)
                row[path] = stats
                if expected is None:
                    expected = packet,info
                else:
                    assert expected==(packet,info),(key,name,path,'changed packet or metadata')
            row['info'] = info
            records.append(row)
            if i==0 or (i+1)%64==0 or i==len(names)+len(warm)-1:
                print(key,i+1,len(names)+len(warm),name,round(time.monotonic()-start,2),flush=True)
        result = dict(method=key,records=records,graphs=sessions['transforms'].graph_info())
        tmp = dest.with_suffix('.part')
        tmp.write_text(json.dumps(result,allow_nan=False))
        tmp.replace(dest)
        print(key,'mean ms',*[round(sum(r[p]['total_ms'] for r in records[len(warm):])/len(names),2)
                              for p in sessions],flush=True)
        del standard,sessions
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('package','out','reference'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--msh-cache',type=Path)
    p.add_argument('--native',type=Path)
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--methods',nargs='+',default=['L','S24','R2','R4'])
    run(p.parse_args())
