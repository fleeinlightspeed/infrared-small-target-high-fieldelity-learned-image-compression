"""Export measured luminance in predetermined test quantiles for a local report.

The packet and floating-luminance hashes are checked before reading any crop.
No image is synthesized from a model other than the declared FTIC-L decoder.
"""
import argparse
import base64
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.ndimage import find_objects,label
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import HERE, Images, Model, sha
from pack import Coder
from policy_data import label as mask_tensor, partitions
from search import luma


def choose(names,rows,main):
    def gain(n):
        return 10*math.log10(rows[n,'L']['sse']/rows[n,main]['sse'])
    by_gain = sorted(names,key=lambda n:(gain(n),n))
    picked = [(f'p{p}',by_gain[round(p/100*(len(names)-1))]) for p in (0,10,25,50,75,90,100)]
    omitted = [n for n in sorted(names) if any(o['missed'] for o in rows[n,'L']['objects'])]
    if omitted:
        picked.append(('miss',omitted[0]))
    return picked


def window(mask,n):
    ids,total = label(mask,np.ones((3,3)))
    areas = np.bincount(ids.ravel(),minlength=total+1)[1:]
    # Center the chart on the largest annotated component, break ties in scan order.
    ry,rx = find_objects(ids)[int(areas.argmax())]
    def span(region):
        start = min(256-n,max(0,(region.start+region.stop-n)//2))
        return slice(start,start+n)
    return span(ry),span(rx)


def values(x):
    return base64.b64encode(np.ascontiguousarray(x,dtype='<f4').tobytes()).decode('ascii')


@torch.no_grad()
def main(a):
    meta = json.loads((a.run/'config.json').read_text())
    names = partitions()['test']
    assert meta['split']=='test' and meta['dy']==1 and meta['names']==names
    assert not meta['shared'] and meta['config_sha256']==a.lock
    records = json.loads((a.run/'rows.json').read_text())
    rows = {(r['name'],r['method']):r for r in records}
    chosen = choose(names,rows,a.primary)
    db = Images()
    gt = zipfile.ZipFile(HERE/'inputs/gt.zip')
    coder = Coder(Model('L'))
    methods = list(dict.fromkeys(['L',a.primary,*a.others]))
    result = dict(size=48,primary=a.primary,methods=methods,lock=a.lock,rows=sha((a.run/'rows.json').read_bytes()),
                  script=sha(Path(__file__).read_bytes()),cases=[])
    for kind,name in chosen:
        x,core,box = db.read([name])
        source = luma(x)[0].contiguous().cpu().numpy()
        mask = mask_tensor(gt,name)[0,0].cpu().numpy().astype(bool)
        roi = window(mask,result['size'])
        item = dict(kind=kind,name=name,x=roi[1].start,y=roi[0].start,source=values(source[roi]),
                    reference=np.flatnonzero(mask[roi]).tolist(),box=np.flatnonzero(box[0,0].cpu().numpy()[roi]).tolist(),
                    prediction=np.flatnonzero(core[0,0].cpu().numpy()[roi]).tolist(),data={})
        for k in methods:
            row = rows[name,k]
            frame = (a.run/'frames'/(Path(name).stem+'_'+k+'.flx')).read_bytes()
            assert sha(frame)==row['sha'] and len(frame)==row['size']
            q,z,rec,dy,idx = coder.decode(frame)
            assert idx==0 and dy==1
            actual = luma(rec)[0].cpu().contiguous().numpy()
            assert sha(actual.tobytes())==row['luma_sha']
            err = (actual.astype('float64')-source)**2
            assert math.isclose(err[mask].sum(),row['sse'],rel_tol=1.e-9)
            item['data'][k] = dict(lum=values(actual[roi]),size=row['size'],sse=row['sse'],
                                   edits=row['edits'],pixels=row['target'],reason=row['reason'],sha=row['sha'])
        result['cases'].append(item)
        print(kind,name,'OK',flush=True)
    a.out.mkdir(exist_ok=False)
    (a.out/'cases.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--primary',required=True)
    p.add_argument('--others',nargs='*',default=[])
    p.add_argument('--lock',required=True)
    p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
