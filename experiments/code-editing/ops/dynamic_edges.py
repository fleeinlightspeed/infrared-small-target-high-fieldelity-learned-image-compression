"""Remeasure the *former* residual footprint on final FLX1 frames, after encoding.

The policy is neither loaded nor run. The archived FB21 geometry is used to
define identical sample pairs. It has no role in selecting compressed frames.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from audit_block_edges import measure,borders
from base import Images,Model,luma,sha,DEVICE,HERE
from block_stream import separate
from pack import Coder
from policy_data import label,partitions

REFERENCE='f6520d1fad34419846ae65105707c1c9491567098e5e1886a943fdc0939c8096'
METHODS=['L','S24','R2','R4']


def read(path):
    return json.loads(path.read_text())


@torch.no_grad()
def run(a):
    order=partitions()['test']
    config=read(a.run/'config.json')
    assert config['split']=='test' and config['dy']==1 and config['names']==order
    assert config['config_sha256']==a.lock and not config['shared']
    assert sha((a.history/'metrics.csv').read_bytes())==REFERENCE
    records={(r['name'],r['method']):r for r in read(a.run/'rows.json') if r['method'] in METHODS}
    with (a.history/'metrics.csv').open() as f:
        earlier={(r['name'],r['method']):r for r in csv.DictReader(f)}
    files=[Path(__file__),HERE/'src/model_id.py']+[Path(sys.modules[k].__file__) for k in
           ('audit_block_edges','anchor_stream','block_stream','base','pack','policy_data')]
    mark=dict(reference=REFERENCE, config=a.lock, rows=sha((a.run/'rows.json').read_bytes()),
              methods=METHODS,names=order,device=DEVICE,torch=str(torch.__version__),
              source={p.name:sha(p.read_bytes()) for p in files})
    a.out.mkdir(exist_ok=True)
    identity=a.out/'info.json'
    if identity.exists():
        assert read(identity)==mark
    else:
        identity.write_text(json.dumps(mark,indent=1))
    db=Images()
    coder=Coder(Model('L'))
    rows=[]
    start=time.monotonic()
    with zipfile.ZipFile(HERE/'inputs/gt.zip') as masks:
        for i,n in enumerate(order):
            stem=Path(n).stem
            dest=a.out/(stem+'.json')
            if not dest.exists():
                blob=(a.history/'history'/(stem+'_BudgetBlock.bin')).read_bytes()
                assert sha(blob)==earlier[n,'BudgetBlock']['sha']
                _,_,mask=separate(blob)
                mask=mask.astype(bool)
                support=sha(mask.astype(np.uint8).tobytes())
                gt=label(masks,n)[0,0].bool().cpu().numpy()
                edge=borders(mask,gt)
                assert support==earlier[n,'L']['support']
                x,_,_=db.read([n])
                raw=luma(x)[0,0].cpu().numpy()
                cache={}
                group=[]
                for k in METHODS:
                    ref=records[n,k]
                    packet=(a.run/'frames'/(stem+'_'+k+'.flx')).read_bytes()
                    assert sha(packet)==ref['sha'] and len(packet)==ref['size']
                    if ref['sha'] not in cache:
                        _,_,rec,dy,idx=coder.decode(packet)
                        assert (dy,idx)==(1.,0)
                        cache[ref['sha']]=luma(rec)[0,0].cpu().numpy()
                    measurement=measure(raw,cache[ref['sha']],gt,edge)
                    assert measurement['luma_sha']==ref['luma_sha']
                    for tag in ('sse','bg'):
                        assert math.isclose(measurement[tag],ref[tag],rel_tol=1.e-9,abs_tol=1.e-6)
                    row=dict(name=n,method=k,size=len(packet),sha=ref['sha'],sites=int(mask.sum()),
                             support=support,**measurement)
                    if k=='L':
                        assert {col:str(value) for col,value in row.items()}==earlier[n,k]
                    group.append(row)
                tmp=dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(group,allow_nan=False))
                os.replace(tmp,dest)
            group=read(dest)
            assert [r['method'] for r in group]==METHODS
            assert all(r['name']==n and r['sha']==records[n,r['method']]['sha'] for r in group)
            rows.extend(group)
            if (i+1)%32==0 or i in (0,len(order)-1):
                print(i+1,len(order),len(rows),n,round(time.monotonic()-start,1),flush=True)
    with (a.out/'metrics.csv').open('w',newline='') as dest:
        f=csv.DictWriter(dest,list(rows[0]),lineterminator='\n')
        f.writeheader()
        f.writerows(rows)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('dynamic-1227/test/test'))
    p.add_argument('--history',type=Path,default=Path('overnight-1227/edges'))
    p.add_argument('--lock',required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
