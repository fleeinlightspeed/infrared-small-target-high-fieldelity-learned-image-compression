"""Decode fixed response-policy packets with no policy, then run independent DNANet."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from scipy.ndimage import label as components, maximum_filter
from scipy.optimize import linear_sum_assignment
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, HERE, Images, Model, sha, torch_data
from pack import Coder
from policy_data import label, partitions, train_images, train_labels
from search import luma

SOURCE = '1ae0a8130c202d5c1a79a4348563540a15c50bce68e2419520bb058a77980bc2'
WEIGHTS = 'beb41f3e2c7cc3c159e66a2dd5c9c99bfef615f258e5a9b65ace94182b6637e1'


def detector(root):
    # Same public architecture, parameters and normalization as src/dna_detect.py.
    source = root/'lib/dnanet/model_DNANet.py'
    assert sha(source.read_bytes())==SOURCE
    sys.path.insert(0,str(root/'lib'))
    from dnanet.model_DNANet import DNANet,Res_CBAM_block
    assert Path(sys.modules['dnanet.model_DNANet'].__file__).resolve()==source.resolve()
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,
                                           type(np.dtype('float64')),type(np.dtype('float32'))]):
        checkpoint = torch_data(root/'cache/dna-official.pt',WEIGHTS)
    assert checkpoint['epoch']==1386 and len(checkpoint['state_dict'])==570
    model = DNANet(1,3,Res_CBAM_block,[2]*4,[16,32,64,128,256],deep_supervision=True)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    assert sum(p.numel() for p in model.parameters())==4696888
    model.eval().requires_grad_(False).to(DEVICE)
    mu = torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
    sigma = torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]

    def infer(gray):
        x = (gray[:,None].round().clamp(0,255)/255.).expand(-1,3,-1,-1)
        logit = model((x-mu)/sigma)[-1]
        assert logit.shape==(1,1,256,256) and logit.isfinite().all()
        return (logit[0,0]>0).cpu().numpy()
    return infer


def groups(mask):
    index,n = components(mask,np.ones((3,3)))
    area = np.bincount(index.ravel(),minlength=n+1)[1:]
    if not n:
        return index,area,np.empty((0,2))
    y,x = np.nonzero(mask)
    center = [np.bincount(index[y,x],weights=t,minlength=n+1)[1:]/area for t in (y,x)]
    return index,area,np.stack(center,axis=1)


def boundary_error(err,mask):
    """Sum of absolute errors in contrast across horizontal or vertical mask edges."""
    assert mask.dtype==np.bool_ and err.shape==mask.shape and err.ndim==2
    count = 0
    total = 0.
    for axis in (0,1):
        boundary = np.diff(mask,axis=axis)
        count += int(boundary.sum())
        total += float(np.abs(np.diff(err,axis=axis)[boundary]).sum())
    return count,total


def metrics(gt,pred,err,core,box):
    # Match ops/verify_predictions.py. A valid pair must be strictly closer than 3 pixels.
    ref,a,pos = groups(gt)
    _,b,est = groups(pred)
    dist = np.linalg.norm(pos[:,None]-est[None],axis=-1)
    valid = dist<3
    i,j = linear_sum_assignment(np.where(valid,dist,(min(dist.shape)+1)*3.))
    matched = j[valid[i,j]]
    covered = np.bincount(ref[pred],minlength=len(a)+1)[1:]>0
    prior = np.bincount(ref[core],minlength=len(a)+1)[1:]>0
    ring = maximum_filter(gt,size=7,mode='constant',cval=False)&~gt
    gt_edges,gt_error = boundary_error(err,gt)
    box_edges,box_error = boundary_error(err,box)
    contrast = 0.
    for k in range(1,len(a)+1):
        obj = ref==k
        surround = maximum_filter(obj,size=7,mode='constant',cval=False)&~gt
        assert surround.any()
        contrast += abs(err[obj].mean()-err[surround].mean())
    return dict(tp=int((pred & gt).sum()),fp=int((pred&~gt).sum()),fn=int((~pred & gt).sum()),
                nobj=len(a),covered=int(covered.sum()),matched=len(matched),
                false_px=int(b.sum()-b[matched].sum()),false_count=len(b)-len(matched),
                small=int((a<=16).sum()),small_hit=int(covered[a<=16].sum()),
                missed=int((~prior).sum()),recovered=int((~prior&covered).sum()),
                ring_px=int(ring.sum()),ring_sse=float((err[ring]**2).sum()),
                gt_edges=gt_edges,gt_edge_error=gt_error,box_edges=box_edges,box_edge_error=box_error,
                contrast_error=contrast,prediction_sha=sha(np.flatnonzero(pred).astype('<i4').tobytes()))


@torch.no_grad()
def evaluate(args):
    if DEVICE=='cuda':
        torch.cuda.set_per_process_memory_fraction(.3)
    entries = []
    by_name = {}
    for root in args.runs:
        config = json.loads((root/'config.json').read_text())
        if entries:
            assert entries[0]['names']==config['names'] and entries[0]['split']==config['split']
        entries.append(config)
        for r in json.loads((root/'rows.json').read_text()):
            key = r['method']
            if args.methods and key!='L' and key not in args.methods:
                continue
            saved = by_name.setdefault(r['name'],{})
            if key in saved:
                assert key=='L' and r['sha']==saved[key][1]['sha']
            else:
                saved[key] = (root,r)
    split = entries[0]['split']
    test = split=='test'
    if test:
        assert entries[0]['names']==partitions()['test'] and not args.count
    else:
        assert split=='train' and args.masks and args.count
    names = entries[0]['names'][:args.count]
    methods = list(by_name[names[0]])
    assert all(list(by_name[n])==methods for n in names)
    if args.methods:
        assert set(methods)==set(args.methods)|{'L'}
    args.out.mkdir(exist_ok=True)
    meta = dict(split=split,names=names,methods=methods,detector_source=SOURCE,weights=WEIGHTS,
                script=sha(Path(__file__).read_bytes()),torch=torch.__version__,device=DEVICE)
    dest = args.out/'info.json'
    if dest.exists():
        assert json.loads(dest.read_text())==meta
    else:
        dest.write_text(json.dumps(meta,indent=1))
    db = Images() if test else train_images()
    masks = zipfile.ZipFile(HERE/'inputs/gt.zip') if test else train_labels(args.masks)
    codec = Coder(Model('L'))
    detect = detector(args.detector_root)
    rows = []
    start = time.monotonic()
    for k,name in enumerate(names):
        stem = Path(name).stem
        record = args.out/(stem+'.json')
        items = by_name[name]
        if record.exists():
            data = json.loads(record.read_text())
            assert [r['method'] for r in data]==methods
            assert all(r['sha']==items[r['method']][1]['sha'] for r in data)
        else:
            x,c,b = db.read([name])
            gt = label(masks,name)[0,0].bool().cpu().numpy()
            core = c[0,0].bool().cpu().numpy()
            box = b[0,0].bool().cpu().numpy()
            cache = {}
            data = []
            for method,(root,row) in items.items():
                frame = (root/'frames'/(stem+'_'+method+'.flx')).read_bytes()
                assert len(frame)==row['size'] and sha(frame)==row['sha']
                if row['sha'] not in cache:
                    q,z,rec,dy,idx = codec.decode(frame)
                    assert dy==1. and idx==0 and codec.encode(q,z)==frame
                    gray = luma(rec)
                    assert sha(gray[0].contiguous().cpu().numpy().tobytes())==row['luma_sha']
                    error = (gray[0].double()-luma(x)[0].double()).cpu().numpy()
                    assert math.isclose(float((error[gt]**2).sum()),row['sse'],rel_tol=1e-9)
                    assert math.isclose(float((error[~gt]**2).sum()),row['bg'],rel_tol=1e-9)
                    cache[row['sha']] = metrics(gt,detect(gray),error,core,box)
                data.append(dict(name=name,method=method,sha=row['sha'],**cache[row['sha']]))
            temp = record.with_suffix('.part')
            temp.write_text(json.dumps(data,allow_nan=False))
            temp.replace(record)
        rows.extend(data)
        if k==0 or (k+1)%32==0 or k+1==len(names):
            print(k+1,len(names),name,round(time.monotonic()-start,1),flush=True)
    with (args.out/'metrics.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for method in methods:
        group = [r for r in rows if r['method']==method]
        def total(key):
            return sum(r[key] for r in group)
        print(method,100*total('tp')/(total('tp')+total('fp')+total('fn')),
              total('matched'),total('nobj'),total('false_px'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--detector-root',type=Path,default=HERE)
    p.add_argument('--methods',nargs='+')
    p.add_argument('--count',type=int)
    p.add_argument('--masks',type=Path)
    evaluate(p.parse_args())
