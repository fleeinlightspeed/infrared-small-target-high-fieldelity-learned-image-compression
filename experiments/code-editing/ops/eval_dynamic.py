"""Real packets with a frozen single-call policy. All scoring follows packet selection."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, HERE, Images, Model, now, sha
from dynamic_codec import load_manifest, variants
from dynamic_geometry import NativeCoder
from pack import Coder
from policy_data import label, partitions, train_images, train_labels
from policy_metrics import aggregate, check_frame, score


def bind(entries,root):
    for row in entries:
        for k in ('weights','templates','world_weights'):
            if row.get(k):
                digest = sha((root/row[k]).read_bytes())
                if row.get(k+'_sha256') and digest!=row[k+'_sha256']:
                    raise ValueError(f'Changed {k} for '+row['name'])
                row[k+'_sha256'] = digest
    return entries


def sources():
    modules = ('action_bank','edit_world','dynamic_policy','dynamic_codec','dynamic_feedback','dynamic_geometry','dynamic_rounds','dynamic_cache','dynamic_sensitivity','dynamic_extend','dynamic_spatial','response_policy',
               'response_codec','policy_metrics','seq_reinforce','search_student','pack','base',
               'policy_data','search','run','coder','impulse','template_world','target_confidence',
               'sft','models.flic','models.tca','models.entropy_models')
    files = [Path(__file__),*[Path(sys.modules[k].__file__) for k in modules]]
    files.extend(Path(__file__).parent/f'validation_{k}.py' for k in ('tangent','frequency','decisions'))
    files.append(Path(__file__).with_name('external_dynamic.py'))
    files.extend(HERE/'src'/f for f in ('model_id.py','codec_env.py'))
    assert len(files)==len({p.name for p in files})
    return {p.name:sha(p.read_bytes()) for p in files}


def check_quantized(coder,frame,q,z,dy,stats):
    if dy==1.:
        return check_frame(coder,frame,q,z,stats)
    start = now()
    new_q,new_z,rec,step,idx = coder.decode(frame)
    elapsed = now()-start
    assert frame[:4]==b'CEL1' and step==dy and idx==0
    assert q.equal(new_q) and new_z.equal(z)
    assert (rec-coder.m.run(q,z,dy)[0]).abs().max()<2e-4
    stats.update(decode_seconds=elapsed,verify_seconds=now()-start-elapsed)
    return rec


def metadata(a,split,names,config):
    return dict(names=names,split=split,shared=a.share,device=DEVICE,dy=float(np.float32(a.dy)),
                gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None,
                torch=str(torch.__version__),cuda=torch.version.cuda,source=sources(),
                config=config,config_sha256=sha(a.config.read_bytes()))


def evaluate(a,split,out,model,coder,methods,config):
    parts = partitions()
    test = split=='test'
    external = split in ('SIRST','IRSTD-1K','native2')
    if external:
        from external_dynamic import external_inputs, external_label
        db,labels,names,extra = external_inputs(a.external,split)
    else:
        names = dict(test=parts['test'],val=parts['val'],hold=parts['train'][583:],
                     fit=parts['train'][:583])[split]
        db = Images() if test else train_images()
        labels = zipfile.ZipFile(HERE/'inputs/gt.zip') if test else train_labels(a.masks)
        extra = {}
    if a.count:
        assert not test and not external and 0<a.count<=len(names)
        names = names[:a.count]
    if test or (external and split!='native2'):
        assert not a.share and a.lock and sha(a.config.read_bytes())==a.lock
    assert names and len(names)==len(set(names))
    out.mkdir(parents=True,exist_ok=True)
    meta = dict(metadata(a,split,names,config),**extra)
    if a.sources:
        assert meta['source']==json.loads(a.sources.read_text()),'Unexpected evaluation code'
    record = out/'config.json'
    if record.exists():
        assert json.loads(record.read_text())==meta
    else:
        record.write_text(json.dumps(meta,indent=1))
    frames = out/'frames'
    frames.mkdir(exist_ok=True)
    results = []
    start = time.monotonic()
    for index,name in enumerate(names):
        stem = Path(name).stem
        checkpoint = frames/(stem+'.json')
        if checkpoint.exists():
            rows = json.loads(checkpoint.read_text())
            assert [row['method'] for row in rows]==['L',*methods]
            for row in rows:
                data = (frames/(stem+'_'+row['method']+'.flx')).read_bytes()
                assert name==row['name'] and row['size']==len(data) and row['sha']==sha(data)
        else:
            x,c,b = db.read([name])
            offset = index%len(methods)
            order = list(methods.items())
            # Rotate the execution order to balance host and GPU timing effects.
            output,z = variants(model,coder,x,c,b,dict(order[offset:]+order[:offset]),a.dy,a.share)
            # Test annotations never reach the candidate selector.
            gt = (external_label if external else label)(labels,name)
            cache,rows = {},[]
            for key in ['L',*methods]:
                packet,q,info = output[key]
                h = sha(packet)
                if h not in cache:
                    stats = {}
                    rec = check_quantized(coder,packet,q,z,meta['dy'],stats)
                    cache[h] = (q,rec,stats)
                expected,rec,stats = cache[h]
                diff = (q-output['L'][1]).abs()
                assert expected.equal(q) and diff.max()<=1
                n = int(diff.sum())
                row = score(name,key,x,c,gt,packet,rec,n)
                row.update(info)
                row.update(stats)
                rows.append(row)
                (frames/(stem+'_'+key+'.flx')).write_bytes(packet)
            tmp = checkpoint.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows,allow_nan=False))
            os.replace(tmp,checkpoint)
        results.extend(rows)
        if not index or (index+1)%16==0 or index+1==len(names):
            print(split,index+1,len(names),name,round(time.monotonic()-start,2),flush=True)
    report = {}
    for key in ['L',*methods]:
        group = [r for r in results if r['method']==key]
        item = aggregate(group)
        if external:
            pixels = 512*512*len(group)
            bg = sum(r['bg'] for r in group)
            item.update(bpp=8*item['bytes']/pixels,
                        bg=10*np.log10(255**2*(pixels-item['target_pixels'])/bg),
                        full=10*np.log10(255**2*pixels/(bg+sum(r['sse'] for r in group))))
        if not a.share:
            item['mean_ms'] = 1e3*sum(r['seconds'] for r in group)/len(group)
        item.update(fallback_bytes=sum(r['reason']=='bytes' for r in group),
                    fallback_quality=sum(r['reason']=='quality' for r in group),
                    unchanged=sum(r['edits']==0 for r in group))
        report[key] = item
        print(split,key,round(item['target']-report['L']['target'],4),
              'bg',round(item['bg']-report['L']['bg'],5),'bytes',item['bytes'],
              'fallback',item['fallback_bytes'],item['fallback_quality'],
              'edits',round(item['edits'],2),'ms',round(item.get('mean_ms',0),1),flush=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/'rows.json').write_text(json.dumps(results,allow_nan=False))
    runtime = dict(elapsed=time.monotonic()-start,threads=torch.get_num_threads(),
                   peak=torch.cuda.max_memory_allocated() if DEVICE=='cuda' else None)
    (out/'runtime.json').write_text(json.dumps(runtime,indent=1))


def run(a):
    entries = json.loads(a.config.read_text())
    config = bind(entries,a.root)
    if a.lock:
        assert sha(a.config.read_bytes())==a.lock and config==json.loads(a.config.read_text())
    if a.bind:
        with a.bind.open('x') as f:
            json.dump(config,f,indent=1)
        print(sha(a.bind.read_bytes()),flush=True)
        return
    methods = load_manifest(a.config,a.root,validation=not a.lock)
    if a.share:
        # Only validation may share a table, and only for the exact same template files.
        table = {}
        for row in config:
            ids = tuple(row[k+'_sha256'] for k in ('templates','world_weights'))
            actor,opts,templates = methods[row['name']]
            ids += (opts.spatial,opts.dictionary,opts.fraction)
            methods[row['name']] = actor,opts,table.setdefault(ids,templates)
    model = Model('L')
    coders = {}
    for split in a.split:
        cls = NativeCoder if split in ('SIRST','IRSTD-1K','native2') else Coder
        if cls not in coders:
            coders[cls] = cls(model)
        coder = coders[cls]
        evaluate(a,split,a.out/split,model,coder,methods,config)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--split',nargs='+',default=['val','hold'],
                   choices=['fit','hold','val','test','IRSTD-1K','SIRST','native2'])
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    p.add_argument('--dy',type=float,default=1.)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--external',type=Path)
    p.add_argument('--count',type=int)
    p.add_argument('--share',action='store_true')
    p.add_argument('--lock',help='SHA-256 of the fully bound manifest')
    p.add_argument('--bind',type=Path)
    p.add_argument('--sources',type=Path,help='Require the pinned source checksums')
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run(p.parse_args())
