"""Measure legacy block boundaries on frozen reconstructions, without any policy.

Use the same horizontal/vertical neighbors for all methods. The historical
budgeted packet is separated into its base, residual and actual pixel support.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, HERE, Images, Model, luma, sha
from block_stream import separate
from pack import Coder
from policy_data import label, partitions


METHODS = ('A','Slim','BudgetBlock','L','C16','C32','G32','Z16')


def borders(mask,gt):
    assert mask.dtype==gt.dtype==np.bool_ and mask.shape==gt.shape==(256,256)
    grid = np.arange(mask.size).reshape(mask.shape)
    i,j = [],[]
    for axis in (0,1):
        crossing = np.diff(mask,axis=axis)
        left = grid[:-1,:] if axis==0 else grid[:,:-1]
        right = grid[1:,:] if axis==0 else grid[:,1:]
        i.append(left[crossing])
        j.append(right[crossing])
    i,j = np.concatenate(i),np.concatenate(j)
    outside = ~(gt.ravel()[i]|gt.ravel()[j])
    return i,j,outside


def counts(x):
    return dict(count=int(x.size),absolute=float(x.sum()),squared=float((x*x).sum()),
                large=int((x>=4).sum()))


def rounded(x):
    return np.rint(x).clip(0,255).astype(np.int32)


def measure(raw,recon,gt,edge):
    assert raw.shape==recon.shape==gt.shape and np.isfinite(recon).all()
    e = recon.astype(np.float64)-raw.astype(np.float64)
    i,j,b = edge
    jump = np.abs(e.ravel()[i]-e.ravel()[j])
    q = rounded(recon)
    err = q-rounded(raw)
    result = dict(luma_sha=sha(recon.astype('<f4').tobytes()),
                  gray_sha=sha(q.astype(np.uint8).tobytes()),
                  target=int(gt.sum()),sse=float(np.square(e[gt]).sum()),
                  bg=float(np.square(e[~gt]).sum()),uint_sse=int(np.square(err[gt]).sum()),
                  uint_bg=int(np.square(err[~gt]).sum()),**counts(jump))
    result.update({'outside_'+k:v for k,v in counts(jump[b]).items()})
    return result


@torch.no_grad()
def run(a):
    if DEVICE=='cuda':
        torch.cuda.set_per_process_memory_fraction(.35)
    names = partitions()['test']
    assert len(names)==664
    if a.smoke:
        names = [names[0],names[100],names[-1]]
    a.out.mkdir(exist_ok=False)
    archive = a.out/'history'
    archive.mkdir()
    codec = {k:Coder(Model(k)) for k in ('A','L')}
    files = [Path(__file__),*[Path(sys.modules[k].__file__) for k in
             ('anchor_a','anchor_stream','block_stream','base','pack','policy_data','model_id')]]
    meta = dict(names=names,methods=list(METHODS),smoke=a.smoke,device=DEVICE,
                gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None,
                torch=torch.__version__,source={p.name:sha(p.read_bytes()) for p in files})
    (a.out/'info.json').write_text(json.dumps(meta,indent=1))
    frozen = {}
    for directory in ('test_final','test_z'):
        for r in json.loads((a.root/directory/'rows.json').read_text()):
            if r['method'] in METHODS:
                key = r['name'],r['method']
                old = frozen.setdefault(key,r)
                assert old['sha']==r['sha'] and old['luma_sha']==r['luma_sha']
    history = {}
    with a.legacy.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['label'] in METHODS[:3]:
                history[r['name'],r['label']] = r
    db = Images()
    start = time.monotonic()
    with zipfile.ZipFile(HERE/'inputs/gt.zip') as masks, (a.out/'metrics.csv').open('w',newline='') as dest:
        for pos,name in enumerate(names,1):
            stem = Path(name).stem
            x,_,_ = db.read([name])
            raw = luma(x)[0,0].cpu().numpy()
            gt = label(masks,name)[0,0].bool().cpu().numpy()
            block = (a.packets/'extraA/block_matched'/(stem+'.bin')).read_bytes()
            anchor = (a.packets/'originalA/packets'/(stem+'.bin')).read_bytes()
            slim,delta,sites = separate(block)
            mask = sites.astype(bool)
            edge = borders(mask,gt)
            packets = dict(A=anchor,Slim=slim,BudgetBlock=block)
            for key in METHODS[3:]:
                folder = 'test_z' if key=='Z16' else 'test_final'
                packets[key] = (a.root/folder/'frames'/(stem+'_'+key+'.flx')).read_bytes()
            cache = {}
            for key,packet in packets.items():
                ref = history[name,key] if key in METHODS[:3] else frozen[name,key]
                token = sha(packet)
                assert token==ref['sha'],(name,key,'packet',token)
                if key=='BudgetBlock':
                    rec = np.clip(cache[sha(slim)]+delta,0.,255.).astype(np.float32)
                elif token in cache:
                    rec = cache[token]
                else:
                    source = codec['A' if key in ('A','Slim') else 'L']
                    _,_,rgb,dy,idx = source.decode(packet)
                    assert dy==1 and idx==0
                    rec = luma(rgb)[0,0].cpu().numpy()
                    cache[token] = rec
                row = dict(name=name,method=key,size=len(packet),sha=token,
                           sites=int(mask.sum()),support=sha(mask.astype(np.uint8).tobytes()),
                           **measure(raw,rec,gt,edge))
                assert row['luma_sha']==ref['luma_sha'],(name,key,'luminance',row['luma_sha'])
                if key in ('A','BudgetBlock'):
                    (archive/(stem+'_'+key+'.bin')).write_bytes(packet)
                if pos==1 and key=='A':
                    writer = csv.DictWriter(dest,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
            if pos==1 or pos%32==0 or pos==len(names):
                dest.flush()
                print(pos,len(names),name,round(time.monotonic()-start,2),flush=True)
    print('Checked packets and decoded luminance for all methods.',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--packets',required=True,type=Path)
    p.add_argument('--legacy',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--smoke',action='store_true',help='Three fixed images to check both decoder environments')
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    run(p.parse_args())
