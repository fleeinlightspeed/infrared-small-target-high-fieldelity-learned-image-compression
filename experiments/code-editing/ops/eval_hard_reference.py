"""Measure the fixed historical Z search against identical FTIC-L packets."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from balance import Balance
from base import DEVICE, HERE, Images, Model, now, sha
from pack import Coder
from policy_data import label, partitions, train_images, train_labels
from policy_metrics import aggregate, check_frame, score


@torch.no_grad()
def measure(model, coder, x, core, box):
    start = now()
    search = Balance(model.net,x,box,core.bool(),coder.tmp)
    packet,q,trace = search.run(16,16,.3,.002,0)
    elapsed = now()-start
    rounds,rem = divmod(trace['measured']-1,25)
    assert rem==0 and 0<=rounds<=16
    assert len(packet)<=len(search.frame)
    assert int((q!=search.q).sum())==trace['edits']
    assert int((q-search.q).abs().sum())<=trace['step']<=rounds
    z = (search.zh-model.med).round()
    stats = dict(seconds=elapsed,passes=rounds,probes=24*rounds,planned=trace['step'],
                 image_backward=rounds,rate_backward=0,reconstructions=rounds+1,
                 trials=trace['tries'],measured=trace['measured'],
                 objective_change=trace['objective_change'],
                 reason='accepted' if trace['edits'] else 'stop')
    return search.frame,packet,q,z,stats,trace


def run(a):
    source = json.loads((a.base/'config.json').read_text())
    split = source['split']
    assert split in ('val','test') and not source['shared']
    names = source['names'][:a.count]
    assert names and names==partitions()[split][:len(names)]
    if split=='test':
        assert len(names)==664 and not a.count
    labels = zipfile.ZipFile(HERE/'inputs/gt.zip') if split=='test' else train_labels(a.masks)
    db = Images() if split=='test' else train_images()
    model = Model('L')
    coder = Coder(model)
    files = [Path(__file__),*[Path(sys.modules[k].__file__) for k in (
             'base','balance','search','pack','policy_metrics','policy_data','sft','run','coder',
             'models.flic','models.tca','models.entropy_models')]]
    meta = dict(split=split,shared=False,names=names,device=DEVICE,torch=torch.__version__,
                gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None,
                cuda=torch.version.cuda,source={p.name:sha(p.read_bytes()) for p in files},
                reference=sha((a.base/'config.json').read_bytes()),
                config=[dict(name='Z16',config=dict(world='search',steps=16,direct=16,saving=8,
                            price=.3,full=.002,allow=0))])
    assert meta['gpu']==source['gpu'] and meta['torch']==source['torch']
    for key in set(meta['source'])&set(source['source']):
        assert meta['source'][key]==source['source'][key],key
    frames = a.out/'frames'
    frames.mkdir(exist_ok=True,parents=True)
    target = a.out/'config.json'
    if target.exists():
        assert meta==json.loads(target.read_text())
    else:
        target.write_text(json.dumps(meta,indent=1))
    all_rows = []
    start = now()
    for index,name in enumerate(names,1):
        stem = Path(name).stem
        stored = frames/(stem+'.json')
        if stored.exists():
            item = json.loads(stored.read_text())
            assert [r['method'] for r in item]==['L','Z16']
            for r in item:
                assert r['name']==name
                assert sha((frames/(stem+'_'+r['method']+'.flx')).read_bytes())==r['sha']
        else:
            x,c,b = db.read([name])
            base,packet,q,z,stats,trace = measure(model,coder,x,c,b)
            # Compare the independent baseline after search is finished.
            first = a.base/'frames'
            assert base==(first/(stem+'_L.flx')).read_bytes()
            l = json.loads((first/(stem+'.json')).read_text())[0]
            assert l['name']==name and l['method']=='L' and sha(base)==l['sha']
            rec = check_frame(coder,packet,q,z,stats)
            assert coder.encode(q,z)==packet
            row = score(name,'Z16',x,c,label(labels,name),packet,rec,trace['edits'])
            row.update(stats)
            item = [l,row]
            (frames/(stem+'_L.flx')).write_bytes(base)
            (frames/(stem+'_Z16.flx')).write_bytes(packet)
            temp = stored.with_suffix('.part')
            temp.write_text(json.dumps(item,allow_nan=False))
            temp.replace(stored)
        all_rows.extend(item)
        if index==1 or index%16==0 or index==len(names):
            print(index,len(names),name,round(now()-start,2),flush=True)
    (a.out/'rows.json').write_text(json.dumps(all_rows,allow_nan=False))
    summary = {'L':aggregate(all_rows[::2]),'Z16':aggregate(all_rows[1::2])}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('Verified historical search on',len(names),'identical starting packets')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--count',type=int)
    run(p.parse_args())
