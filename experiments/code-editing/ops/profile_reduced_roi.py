"""Independently time the single-image encoder on the 16 held-out training images."""
import argparse
import gc
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
from zlib import decompress

import numpy as np
import torch
from base import DEVICE,HERE,now,sha
from policy_data import partitions
from profile_reduced import Intervals,write
from reduced_infer import Encoder


@torch.no_grad()
def profile(a):
    assert DEVICE=='cuda'
    names=partitions()['val']
    assert len(names)==len(set(names))==16
    selected=json.loads((a.results/'roichoice/selection.json').read_text())['selected']
    selected.update(json.loads((a.results/'sparsechoice/selection.json').read_text())['selected'])
    refs={}
    for folder in [a.results/'roival',a.results/'matchval']:
        config=json.loads((folder/'config.json').read_text())
        assert config['names']==names and config['split']=='val'
        for r in json.loads((folder/'rows.json').read_text()):
            k=r['method'],r['name']
            assert refs.setdefault(k,r)['sha']==r['sha']
    root=HERE/'inputs/correction'
    masks=json.loads(decompress((root/'train_predictions.z').read_bytes()))
    inputs={}
    with ZipFile(root/'train.zip') as archive:
        for name in names:
            mask=np.zeros((256,256),np.uint8)
            mask.flat[masks[name]]=1
            inputs[name]=(archive.read(name),mask)
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[]
    rows=[]
    for suite in a.suites:
        for job in json.loads(suite.read_text()):
            assert job['mode']=='roi'
            k=job['name']
            if job in jobs:
                continue
            assert not any(j['name']==k for j in jobs)
            jobs.append(job)
            enc=Encoder(a.config,suite,k,Path.cwd(),fast=True)
            meter=Intervals()
            handles=meter.attach('gs',enc.model.net.g_s)+meter.attach('tca',enc.model.net.tca)
            if enc.predictor:
                enc.predictor=meter.wrap('proxy',enc.predictor)
            if enc.refiner:
                enc.refiner=meter.wrap('delta',enc.refiner)
            # Warm up model, graph cache and entropy coding. Exclude this call from statistics.
            enc.compress(*inputs[names[0]])
            meter.read()
            for name in names:
                start=now()
                packet,stats=enc.compress(*inputs[name])
                end=now()
                timing=meter.read()
                reference=k
                if job['observation']=='adaptive':
                    route=selected[k]
                    pred=refs[route['zero'],name]['difficulty']
                    branch='initial' if pred>=route['cut'] else 'zero'
                    assert stats['branch']==branch
                    reference=route[branch]
                r=refs[reference,name]
                assert timing['gs_calls']==stats['reconstructions']==r['reconstructions']
                assert stats['sha256']==sha(packet)==r['sha'] and stats['bytes']==r['size']
                assert stats['edits']==r['edits']
                assert len(packet)<=stats['baseline_bytes'] and packet[:4]==b'FLX1'
                total=stats['encode_ms']
                rest=total-sum(v for col,v in timing.items() if col.endswith('_ms'))
                rows.append(dict(method=k,name=name,reference=reference,sha=r['sha'],ms=total,
                                 wall_ms=1000*(end-start),**timing,other_ms=rest))
            for h in handles:
                h.remove()
            del enc
            gc.collect()
            torch.cuda.empty_cache()
            print(k,len(rows),flush=True)
    write(a.out/'intervals.csv',rows)
    result=[]
    for j in jobs:
        k=j['name']
        group=[r for r in rows if r['method']==k]
        timing={col:mean(x[col] for x in group) for col in group[0]
                if col=='ms' or col.endswith(('_ms','_calls'))}
        result.append(dict(method=k,images=len(group),**timing))
    write(a.out/'summary.csv',result)
    source=[Path(__file__),Path(__file__).with_name('profile_reduced.py'),
            HERE/'src/reduced_infer.py',HERE/'src/reduced_dynamic.py',HERE/'src/reduced_roi.py']
    record=dict(split='val',names=names,methods=jobs,verified=len(rows),device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),sources={p.name:sha(p.read_bytes()) for p in source})
    (a.out/'settings.json').write_text(json.dumps(record,indent=2))
    print('Independent packet and count matches',len(rows),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('config','results','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--suites',type=Path,nargs='+',required=True)
    profile(p.parse_args())
