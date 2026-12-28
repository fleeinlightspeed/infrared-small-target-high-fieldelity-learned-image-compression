"""Evaluate frozen encoder policies. All per-image decisions precede mask loading."""
import argparse
import json
import os
from pathlib import Path
import sys
import zipfile

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, HERE, Images, Model, now, sha
from pack import Coder
from policy_data import label, partitions, train_images, train_labels
from policy_metrics import aggregate, check_frame, score
from response_codec import Options, encode_policy, load_actor, probe_state
from search_student import State
from template_world import load_templates


def read_config(path):
    policies = {}
    for entry in json.loads(path.read_text()):
        key = entry['name']
        if key in policies or key == 'L' or not key.replace('_','').isalnum():
            raise ValueError(f'Invalid or duplicate variant {key}')
        for role in ('weights','templates','world_weights'):
            if entry.get(role) and entry.get(role+'_sha256'):
                if sha(Path(entry[role]).read_bytes())!=entry[role+'_sha256']:
                    raise ValueError(f'Checksum mismatch for {key}, {role}')
        actor = load_actor(entry.get('weights'), DEVICE)
        templates = (load_templates(entry['templates'],entry.get('world_weights'),DEVICE)
                     if entry.get('templates') else None)
        policies[key] = (actor, Options(**entry['config']), templates)
    return policies


@torch.no_grad()
def encode_variants(model, coder, x, c, box, variants, share):
    start = now()
    y,z = model.enc(x,box)
    q, r = y.round(), z.round()
    baseline = coder.encode(q,r)
    base_t = now()-start
    out = {'L':(baseline,q,dict(seconds=base_t,reason='original'))}
    begin = now()
    zh = r+model.med
    net = model.net
    h = torch.cat((net.h_mean_s(zh), net.h_scale_s(zh)),1)
    mu,sd,_ = net.tca(h,q)
    s = State(y,q,mu,sd,x,c,box)
    init = now()-begin
    bank = None
    if share and c.any():
        bank = probe_state(net,s,h,None,Options(direct=64,saving=16))
    for name,(actor,config,templates) in variants.items():
        t = now()
        packet, edited, info = encode_policy(model,coder,s,r,h,baseline,actor,config,
                                               initial_probes=bank,templates=templates)
        elapsed = now()-t
        # A shared initial pass is a diagnostic shortcut and cannot stand in for timing.
        info['seconds'] = None if share else base_t+init+elapsed
        assert len(packet) <= len(baseline)
        assert (edited-q).abs().sum() <= config.steps
        out[name] = (packet,edited,info)
    return out,r


def record_meta(a, names):
    files = [Path(__file__), *[Path(sys.modules[k].__file__) for k in
             ('action_bank','edit_world','response_policy','response_codec','policy_metrics',
              'seq_reinforce','search_student','pack','base','policy_data','search','run','coder','impulse','template_world',
              'target_confidence','sft','models.flic','models.tca','models.entropy_models')]]
    config = json.loads(a.config.read_text())
    for entry in config:
        for key in ('weights','templates','world_weights'):
            if entry.get(key):
                entry[key+'_sha256'] = sha(Path(entry[key]).read_bytes())
    return dict(split=a.split,names=names,config=config,config_sha256=sha(a.config.read_bytes()),
                shared=a.share,device=DEVICE,
                gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None,
                torch=torch.__version__, cuda=torch.version.cuda,
                source={f.name:sha(f.read_bytes()) for f in files})


def evaluate(a):
    if DEVICE=='cuda' and a.limit_memory:
        torch.cuda.set_per_process_memory_fraction(.33)
    split = partitions()
    test = a.split in ('test32','test')
    names = dict(train=split['train'][:583],hold=split['train'][583:],val=split['val'],
                 test32=split['test'][:32],test=split['test'])[a.split][:a.count]
    assert names and len(set(names))==len(names)
    if a.split=='test':
        assert not a.share and len(names)==664
    db = Images() if test else train_images()
    labels = zipfile.ZipFile(HERE/'inputs/gt.zip') if test else train_labels(a.masks)
    model = Model('L')
    coder = Coder(model)
    variants = read_config(a.config)
    meta = record_meta(a,names)
    if a.split=='test':
        if meta['config']!=json.loads(a.config.read_text()):
            raise ValueError('Full evaluation needs a manifest with all policy checksums')
    a.out.mkdir(exist_ok=True)
    meta_file = a.out/'config.json'
    if meta_file.exists():
        assert json.loads(meta_file.read_text())==meta, 'Refusing to mix evaluations'
    else:
        meta_file.write_text(json.dumps(meta,indent=1))
    directory = a.out/'frames'
    directory.mkdir(exist_ok=True)
    start = now()
    all_rows = []
    for i,name in enumerate(names):
        stem = Path(name).stem
        record = directory / (stem+'.json')
        if record.exists():
            per_image = json.loads(record.read_text())
            assert [row['method'] for row in per_image]==['L',*variants]
            for row in per_image:
                assert row['name']==name
                raw = (directory/(stem+'_'+row['method']+'.flx')).read_bytes()
                assert len(raw)==row['size'] and sha(raw)==row['sha']
        else:
            x,c,b = db.read([name])
            choices, r = encode_variants(model,coder,x,c,b,variants,a.share)
            # Only after all packets have been chosen do we fetch the evaluation label.
            gt = label(labels, name)
            base_q = choices['L'][1]
            cache, per_image = {}, []
            for key, (packet,q,info) in choices.items():
                token = sha(packet)
                if token not in cache:
                    timings = {}
                    rec = check_frame(coder,packet,q,r,timings)
                    cache[token] = (q,rec,timings)
                old,rec,timings = cache[token]
                assert old.equal(q)
                n = int((q!=base_q).sum())
                row = score(name,key,x,c,gt,packet,rec,n)
                row.update(info)
                row.update(timings)
                per_image.append(row)
                (directory/(stem+'_'+key+'.flx')).write_bytes(packet)
            temp = record.with_suffix('.part')
            temp.write_text(json.dumps(per_image, allow_nan=False))
            os.replace(temp,record)
        all_rows.extend(per_image)
        if (i+1)%16==0 or i==0 or i+1==len(names):
            print(i+1,len(names),name,round(now()-start,2),flush=True)
    report = {}
    for method in ['L',*variants]:
        rows = [r for r in all_rows if r['method']==method]
        stats = aggregate(rows)
        stats['fallback_bytes'] = sum(r['reason']=='bytes' for r in rows)
        stats['fallback_quality'] = sum(r['reason']=='quality' for r in rows)
        stats['unchanged'] = sum(r['edits']==0 for r in rows)
        if not a.share:
            stats['mean_ms'] = 1e3 * sum(r['seconds'] for r in rows)/len(rows)
        stats['decode_ms'] = 1e3 * sum(r['decode_seconds'] for r in rows)/len(rows)
        report[method]=stats
        print(method, json.dumps(stats,allow_nan=False), flush=True)
    (a.out/'rows.json').write_text(json.dumps(all_rows,allow_nan=False))
    (a.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    runtime = dict(elapsed=now()-start,device=DEVICE,threads=torch.get_num_threads(),
                   deterministic=torch.are_deterministic_algorithms_enabled(),
                   cudnn=torch.backends.cudnn.version())
    if DEVICE=='cuda':
        runtime.update(peak_allocated=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved())
    (a.out/'runtime.json').write_text(json.dumps(runtime,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=['train','hold','val','test32','test'],required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--share',action='store_true',help='Share probes across validation alternatives')
    p.add_argument('--limit-memory',action='store_true')
    p.add_argument('--count',type=int)
    evaluate(p.parse_args())
