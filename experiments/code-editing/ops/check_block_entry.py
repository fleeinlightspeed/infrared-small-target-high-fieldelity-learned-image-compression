"""Exercise the public entry point; for zero jobs remove g_s before encoding."""
import argparse
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np
import torch

from base import DEVICE,HERE,Model,sha
from pack import Coder
from reduced_infer import Encoder


def main(a):
    meta=json.loads((a.folder/'config.json').read_text())
    assert meta['split']=='dev'
    suite=json.loads(a.suite.read_text())
    assert suite==meta['jobs'] and sha(a.suite.read_bytes())==meta['manifest']
    rows={(r['method'],r['name']):r for r in json.loads((a.folder/'rows.json').read_text())}
    head=HERE/'inputs/correction'
    prediction=json.loads(zlib.decompress((head/'train_predictions.z').read_bytes()))
    names=meta['names'][:a.count]
    assert len(names)==a.count
    with zipfile.ZipFile(head/'train.zip') as inp:
        images={n:inp.read(n) for n in names}
    masks={}
    for n in names:
        masks[n]=np.zeros((256,256),np.uint8)
        masks[n].flat[prediction[n]]=1
        assert np.count_nonzero(masks[n])
    # Receiver is independent and never sees the mask or any policy weights.
    receiver=Coder(Model('L'))
    for job in suite:
        key=job['name']
        if a.methods and key not in a.methods:
            continue
        one=job['observation']=='initial'
        encoder=Encoder(a.config,a.suite,key,a.root,fast=a.fast)
        if one:
            try:
                encoder.omit_synthesis()
                raise AssertionError('One-call policy incorrectly allowed g_s removal')
            except ValueError:
                pass
            calls=[]
            hook=encoder.model.net.g_s.register_forward_hook(lambda *_:calls.append(1))
        else:
            encoder.omit_synthesis()
            assert not hasattr(encoder.model.net,'g_s')
        results=[]
        for name in names:
            if one:
                calls.clear()
            packet,info=encoder.compress(images[name],masks[name])
            assert not one or len(calls)==1
            assert info['reconstructions']==int(one) and len(packet)<=info['baseline_bytes']
            assert sha(packet)==info['sha256'] and packet.startswith(b'FLX1')
            expected=rows[key,name]
            matched=sha(packet)==expected['sha']
            if a.fast:
                assert matched,(key,name,sha(packet),expected['sha'])
            q,r,rec,dy,index=receiver.decode(packet)
            assert dy==1. and index==0 and rec.shape==(1,3,256,256) and rec.isfinite().all()
            assert ((q-q.round()).abs().max()==0) and (r-r.round()).abs().max()==0
            if one:
                calls.clear()
            plain,empty=encoder.compress(images[name],np.zeros_like(masks[name]))
            assert empty['reconstructions']==empty['edits']==0 and len(plain)==empty['baseline_bytes']
            assert not one or not calls
            assert plain.startswith(b'FLX1') and sha(plain)==empty['sha256']
            results.append(dict(name=name,bytes=len(packet),edits=info['edits'],sha=sha(packet),
                same_as_dev=matched,calls=info['reconstructions'],empty_calls=0,independent_decode=True))
        if one:
            hook.remove()
        print(json.dumps(dict(method=key,device=DEVICE,fast=a.fast,removed_g_s=not one,results=results)),
              flush=True)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--count',type=int,default=2)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--methods',nargs='+')
    p.add_argument('--fast',action='store_true')
    main(p.parse_args())
