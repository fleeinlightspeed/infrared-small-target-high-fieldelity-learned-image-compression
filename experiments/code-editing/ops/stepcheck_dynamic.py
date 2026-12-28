"""Exercise every advertised budget in the released serial encoder (no test labels)."""
import argparse
import gc
import io
import json
from pathlib import Path
import sys
import time
import zipfile
import zlib

import numpy as np
from PIL import Image
import torch

from check_dynamic_release import load, read, sha


def inputs(root, size, name):
    if size==256:
        path = root/'correction'
        f = path/'train.zip'
        indices = json.loads(zlib.decompress((path/'train_predictions.z').read_bytes()))[name]
    else:
        path = root/'native'
        f = path/'raw.zip'
        indices = read(path/'hints.json')[name]['indices']
    with zipfile.ZipFile(f) as frames:
        pixels = frames.read(name)
    def png(ids):
        mask = np.zeros((size,size),np.uint8)
        mask.flat[ids] = 255
        stream = io.BytesIO()
        Image.fromarray(mask).save(stream,format='PNG')
        return stream.getvalue()
    assert indices
    return pixels,png(indices),png([])


@torch.no_grad()
def run(a):
    codec,_,_ = load(a.package)
    begin = time.monotonic()
    book = dict(script=sha(Path(__file__).read_bytes()),
                loader=sha(Path(sys.modules['check_dynamic_release'].__file__).read_bytes()),
                release=sha((a.package/'SHA256SUMS').read_bytes()),tests=[],errors=[])
    # Fixed development images, both with a nonempty prediction.
    examples = {}
    for size, folder in [(256,a.val),(512,a.native)]:
        conf = read(folder/'config.json')
        assert conf['split']==('val' if size==256 else 'native2')
        name = conf['names'][0]
        ref = {r['method']:r for r in read(folder/'rows.json') if r['name']==name}
        examples[size] = name,ref,inputs(a.inputs,size,name)
    selected = ('sha256','luma_sha256','steps','side','integer_edits','actor_calls','decisions',
                'planned','attempted','reason','bytes','baseline_bytes')
    for method,rounds in [('S24',1),('R2',2),('R4',4)]:
        expected = {}
        for fast in [False, True]:
            encoder = codec.Encoder(a.package/'frozen.json',method,graph=fast,reuse=fast)
            # A non-monotone permutation makes state carryover detectable.
            for budget in [(i*17)%33 for i in range(33)]:
                for side,(name,ref,(raw,mask,blank)) in examples.items():
                    packet,r = encoder.compress(raw,mask,steps=budget)
                    assert r['side']==side and r['steps']==budget
                    assert r['actor_calls']<=min(rounds,budget)
                    assert 0<=r['integer_edits']<=r['attempted']<=r['planned']<=r['decisions']<=budget
                    assert len(packet)==r['bytes']<=r['baseline_bytes']==ref['L']['size']
                    assert r['sha256']==sha(packet)
                    anchor = ('L' if budget==0 else
                              'S'+str(budget) if method=='S24' and budget in (8,16,24,32) else
                              method if method in ('R2','R4') and budget==32 else None)
                    if anchor in ref:
                        assert (r['sha256'],r['luma_sha256'])==(ref[anchor]['sha'],ref[anchor]['luma_sha'])
                    row = dict(method=method,name=name,empty=False,**{k:r[k] for k in selected})
                    if fast:
                        assert (packet,row)==expected[side,budget]
                    else:
                        expected[side,budget] = packet,row
                    book['tests'].append(dict(fast=fast,**row))
            for side,(name,ref,(raw,mask,blank)) in examples.items():
                base,_ = encoder.compress(raw,blank,steps=0)
                packet,r = encoder.compress(raw,blank,steps=32)
                assert base==packet and not r['decisions'] and not r['actor_calls'] and not r['integer_edits']
                book['tests'].append(dict(method=method,name=name,empty=True,fast=fast,
                                          **{k:r[k] for k in selected}))
                for bad in [-1,33,1.5,True]:
                    try:
                        encoder.compress(raw,mask,steps=bad)
                    except ValueError:
                        book['errors'].append([method,side,fast,str(bad)])
                    else:
                        raise AssertionError('Invalid budget was accepted')
            print(method,'fast' if fast else 'ordinary',len(book['tests']),
                  round(time.monotonic()-begin,2),flush=True)
            del encoder
            gc.collect()
            torch.cuda.empty_cache()
    a.out.mkdir(exist_ok=False)
    (a.out/'steps.json').write_text(json.dumps(book,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('package','out','val','native'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    run(p.parse_args())
