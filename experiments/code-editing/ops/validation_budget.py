"""Additional validation-only edit budgets with exactly the frozen C32/G32 weights."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, Model, sha
from eval_hard_reference import measure
from eval_response import encode_variants
from pack import Coder
from policy_data import label, partitions, train_images, train_labels
from policy_metrics import aggregate, check_frame, score
from response_infer import load_policy

DIGEST = '5079b32ddbe6e76baf05be0e46d07f9d5a9c0937bbd71cd71a8407e137ba940b'


@torch.no_grad()
def compare(a):
    assert sha(a.manifest.read_bytes())==DIGEST
    raw = json.loads(a.manifest.read_text())
    entries,variants = [],{}
    for method in ('C32','G32'):
        spec = next(v for v in raw if v['name']==method)
        actor,opts,world = load_policy(a.manifest,method,root=Path('.'))
        for cap in (8,16,32):
            key = method+'_cap'+str(cap)
            entries.append(dict(spec,name=key,config=dict(spec['config'],steps=cap)))
            variants[key] = actor,replace(opts,steps=cap),world
    entries.append(dict(name='Z16',config=dict(world='search',steps=16,direct=16,saving=8,
                                               price=.3,full=.002,allow=0)))
    split = partitions()
    source = [Path(__file__),*[Path(sys.modules[k].__file__) for k in
              ('eval_response','eval_hard_reference','response_codec','response_policy','response_infer',
               'template_world','balance','base','pack','policy_metrics','policy_data')]]
    assert len(set(p.name for p in source))==len(source)
    info = dict(shared=False,device=DEVICE,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                cuda=torch.version.cuda,source={p.name:sha(p.read_bytes()) for p in source},
                config=entries,frozen_sha256=DIGEST)
    db = train_images()
    labels = train_labels(a.masks)
    codec = Model('L')
    coder = Coder(codec)
    a.out.mkdir(exist_ok=False)
    start = time.monotonic()
    for part in ('val','hold'):
        names = split['val'] if part=='val' else split['train'][583:]
        assert len(names)==(16 if part=='val' else 64) and not set(names)&set(split['test'])
        dest = a.out/('curve_'+part)
        frames = dest/'frames'
        frames.mkdir(parents=True)
        (dest/'config.json').write_text(json.dumps(dict(info,names=names,split=part),indent=1))
        all_rows = []
        for i,name in enumerate(names,1):
            x,core,box = db.read([name])
            outcomes,z = encode_variants(codec,coder,x,core,box,variants,False)
            anchor,frame,q,hyper,stats,trace = measure(codec,coder,x,core,box)
            assert anchor==outcomes['L'][0] and hyper.equal(z)
            assert trace['edits']==int((q!=outcomes['L'][1]).sum())
            outcomes['Z16'] = frame,q,stats
            gt = label(labels,name)
            per_image = []
            stem = Path(name).stem
            for key,(packet,ints,metrics) in outcomes.items():
                rec = check_frame(coder,packet,ints,z,metrics)
                count = int((ints!=outcomes['L'][1]).sum())
                item = score(name,key,x,core,gt,packet,rec,count)
                item.update(metrics)
                per_image.append(item)
                (frames/(stem+'_'+key+'.flx')).write_bytes(packet)
            all_rows.extend(per_image)
            (frames/(stem+'.json')).write_text(json.dumps(per_image,allow_nan=False))
            if i==1 or i%8==0:
                print(part,i,len(names),name,round(time.monotonic()-start,2),flush=True)
        summary = {k:aggregate([row for row in all_rows if row['method']==k]) for k in outcomes}
        (dest/'summary.json').write_text(json.dumps(summary,indent=1,allow_nan=False))
        (dest/'rows.json').write_text(json.dumps(all_rows,allow_nan=False))
    print('Finished validation curve at three edit caps and original Z16',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    compare(p.parse_args())
