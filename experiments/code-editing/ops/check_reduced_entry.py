"""Check the public encoder on one archived input against saved packet hashes."""
import argparse
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np
import torch
from base import HERE,sha
from reduced_infer import Encoder


def main(a):
    meta = json.loads((a.folder/'config.json').read_text())
    assert meta['split'] in ('val','hold','test')
    rows = json.loads((a.folder/'frames/0000.json').read_text())
    name = meta['names'][0]
    if meta['split']=='test':
        archive = HERE/'inputs/raw.zip'
        pred = HERE/'inputs/prediction.z'
    else:
        archive = HERE/'inputs/correction/train.zip'
        pred = HERE/'inputs/correction/train_predictions.z'
    with zipfile.ZipFile(archive) as z:
        image = z.read(name)
    indices = json.loads(zlib.decompress(pred.read_bytes()))[name]
    mask = np.zeros((256,256),np.uint8)
    mask.flat[indices] = 1
    methods = a.methods or [j['name'] for j in meta['jobs']]
    assert methods
    for key in methods:
        expected = next(r for r in rows if r['method']==key)
        enc = Encoder(a.config,a.suite,key,Path.cwd(),fast=a.fast)
        counts = []
        hook = enc.model.net.g_s.register_forward_hook(lambda *_: counts.append(1))
        packet,details = enc.compress(image,mask)
        assert len(counts)==details['reconstructions']==expected['reconstructions']
        assert details['sha256']==sha(packet)==expected['sha']
        assert packet[:4]==b'FLX1' and len(packet)==expected['size']
        for field in ('route','schedule','shortcut','branch','observation','criterion','rebased_after'):
            if field in expected:
                assert details[field]==expected[field]
        counts.clear()
        plain,info = enc.compress(image,mask*0)
        assert info['reconstructions']==0 and not counts and info['edits']==0 and plain[:4]==b'FLX1'
        assert info['sha256']==sha(plain) and len(plain)==info['baseline_bytes']
        hook.remove()
        print(key,details['reconstructions'],details['bytes'],'OK',flush=True)
        del enc
        torch.cuda.empty_cache()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser()
    for flag in ('folder','suite','config'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--methods',nargs='+')
    p.add_argument('--fast',action='store_true')
    main(p.parse_args())
