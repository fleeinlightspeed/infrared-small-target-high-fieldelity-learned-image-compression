"""Re-decode the frozen files with a window centered on every missed test instance."""
import argparse
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.ndimage import label
import torch

from inspect_dynamic_cases import window, values
from base import HERE, Images, Model, sha
from pack import Coder
from policy_data import label as mask_tensor, partitions
from search import luma


METHODS = ('L','S24','C16','R2','R4')


@torch.no_grad()
def run(a):
    names = partitions()['test']
    meta = json.loads((a.run/'config.json').read_bytes())
    assert meta['split']=='test' and meta['dy']==1 and meta['names']==names
    assert not meta['shared'] and meta['config_sha256']==a.lock
    data = (a.run/'rows.json').read_bytes()
    rows = {(r['name'],r['method']):r for r in json.loads(data) if r['method'] in METHODS}
    paths = [Path(__file__)]+[Path(sys.modules[k].__file__) for k in
                              ('inspect_dynamic_cases','base','pack','policy_data','search')]
    result = dict(size=48,methods=METHODS,lock=a.lock,rows=sha(data),
                  files={p.name:sha(p.read_bytes()) for p in paths},cases=[])
    db, coder = Images(), Coder(Model('L'))
    labels = zipfile.ZipFile(HERE/'inputs/gt.zip')
    for name in sorted(names):
        missed = [o['id'] for o in rows[name,'L']['objects'] if o['missed']]
        if not missed:
            continue
        x,core,box = db.read([name])
        source = luma(x)[0].contiguous().cpu().numpy()
        cv = core[0,0].cpu().numpy().astype(bool)
        box = box[0,0].cpu().numpy().astype(bool)
        gt = mask_tensor(labels,name)[0,0].cpu().numpy().astype(bool)
        ids,count = label(gt,np.ones((3,3)))
        assert [i for i in range(1,count+1) if not cv[ids==i].any()]==missed
        signals = {}
        for k in METHODS:
            row = rows[name,k]
            frame = (a.run/'frames'/(Path(name).stem+'_'+k+'.flx')).read_bytes()
            assert len(frame)==row['size'] and sha(frame)==row['sha']
            _,_,rec,dy,idx = coder.decode(frame)
            assert idx==0 and dy==1
            v = luma(rec)[0].contiguous().cpu().numpy()
            assert sha(v.tobytes())==row['luma_sha']
            signals[k] = v
        for j in missed:
            region = ids==j
            roi = window(region,result['size'])
            assert region[roi].sum()==region.sum()
            item = dict(kind='miss'+str(len(result['cases'])+1),name=name,id=j,
                        x=roi[1].start,y=roi[0].start,source=values(source[roi]),
                        reference=np.flatnonzero(gt[roi]).tolist(),focus=np.flatnonzero(region[roi]).tolist(),
                        prediction=np.flatnonzero(cv[roi]).tolist(),box=np.flatnonzero(box[roi]).tolist(),data={})
            for k,v in signals.items():
                r = rows[name,k]
                obj = r['objects'][j-1]
                assert obj['id']==j and obj['area']==region.sum() and obj['missed']
                assert math.isclose(np.square(v[region].astype(float)-source[region]).sum(),obj['sse'],rel_tol=1.e-9)
                item['data'][k] = dict(lum=values(v[roi]),size=r['size'],sse=r['sse'],pixels=r['target'],
                                       edits=r['edits'],reason=r['reason'],sha=r['sha'],object_sse=obj['sse'])
            result['cases'].append(item)
        print('Verified',name,missed,flush=True)
    assert len(result['cases'])==18
    a.out.mkdir(exist_ok=False)
    (a.out/'instances.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':')))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lock',required=True)
    run(p.parse_args())
