"""Verify released command lines and repeated-use sessions on the same source."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import zlib

import numpy as np
from PIL import Image


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text())


def run(a):
    # Do not rely on anything in the training source tree.
    root = a.package.resolve()
    meta = load(a.reference/'config.json')
    chosen = a.method or load(root/'frozen.json')[0]['name']
    row = next(r for r in load(root/'frozen.json') if r['name']==chosen)
    assert row in meta['config']
    side = meta.get('size',256)
    if side==512:
        assert meta['split'] in ('native2','IRSTD-1K')
        raw = zipfile.ZipFile(a.inputs/'native/raw.zip')
        tips = {k:v['indices'] for k,v in load(a.inputs/'native/hints.json').items()}
    elif meta['split']=='test':
        raw = zipfile.ZipFile(a.inputs/'raw.zip')
        tips = json.loads(zlib.decompress((a.inputs/'prediction.z').read_bytes()))
    else:
        raw = zipfile.ZipFile(a.inputs/'correction/train.zip')
        tips = json.loads(zlib.decompress((a.inputs/'correction/train_predictions.z').read_bytes()))
    records = load(a.reference/'rows.json')
    candidate = next(r for r in records if r['method']==chosen and r['edits']>0)
    name = candidate['name']
    base = next(r for r in records if r['method']=='L' and r['name']==name)
    image = raw.read(name)
    mask = np.zeros((side,side),np.uint8)
    mask.flat[tips[name]] = 255
    buffer = io.BytesIO()
    Image.fromarray(mask).save(buffer,format='PNG')
    pred = buffer.getvalue()
    report = dict(name=name,model=chosen,source=sha(image),prediction=sha(pred),dy=meta['dy'],
                  release=sha((root/'SHA256SUMS').read_bytes()),script=sha(Path(__file__).read_bytes()))
    a.out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src,prior = tmp/name,tmp/'prediction.png'
        src.write_bytes(image)
        prior.write_bytes(pred)
        def call(*args):
            cmd = [sys.executable,str(root/'src/dynamic_infer.py'),*map(str,args)]
            result = subprocess.run(cmd,cwd=tmp,check=True,stdout=subprocess.PIPE,text=True)
            return json.loads(result.stdout.splitlines()[-1])
        args = ['encode','--image',src,'--dy',meta['dy']]
        if a.method:
            args.extend(['--method',a.method])
        a1,a2,trace = tmp/'detected.flx',tmp/'cached.flx',tmp/'trace.json'
        report['detected'] = call(*args,'--msh-cache',a.msh_cache.resolve(),'--out',a1)
        report['cached'] = call(*args,'--prediction',prior,'--out',a2,'--reuse','--trace',trace)
        assert a1.read_bytes()==a2.read_bytes() and sha(a2.read_bytes())==candidate['sha']
        assert load(trace)['info']['integer_edits']==candidate['edits']
        view,y = tmp/'decoded.png',tmp/'luma.npy'
        report['decoded'] = call('decode','--packet',a2,'--out',view,'--float-out',y)
        vals = np.load(y,allow_pickle=False)
        assert sha(vals.tobytes())==candidate['luma_sha']
        with Image.open(view) as im:
            assert im.mode=='L' and np.array_equal(np.array(im),np.rint(vals).clip(0,255).astype('uint8'))
        print('CLI parity',name,candidate['sha'],flush=True)
    sys.path.insert(0,str(root/'src'))
    from dynamic_infer import Encoder
    import dynamic_infer
    assert Path(dynamic_infer.__file__).resolve().parent==root/'src'
    enc = Encoder(root/'frozen.json',method=chosen,graph=True,reuse=True)
    budgets = list(dict.fromkeys([0,1,7,row['config']['steps'],32]))
    report['session'] = []
    for limit in budgets:
        trace = []
        packet,info = enc.compress(image,pred,steps=limit,dy=meta['dy'],trace=trace)
        assert info['steps']==limit and 0<=info['integer_edits']<=info['decisions']<=limit
        assert info['actor_calls']<=row['config'].get('rounds',1)
        assert info['bytes']==len(packet)<=base['size'] and info['baseline_bytes']==base['size']
        if limit in (0,row['config']['steps']):
            assert sha(packet)==(base if not limit else candidate)['sha']
        report['session'].append(info)
    for limit in (-1,33,1.5,True):
        try:
            enc.compress(image,pred,steps=limit)
        except ValueError:
            continue
        raise AssertionError('Invalid budget accepted')
    (a.out/'result.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    print('Budgets',budgets,'and invalid-input rejection verified',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('package','reference','msh-cache','out'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--method')
    run(p.parse_args())
