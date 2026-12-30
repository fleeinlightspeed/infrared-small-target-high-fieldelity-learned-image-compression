"""Paired evaluation of reduced encoder synthesis. Run from the private data root."""
import argparse
from copy import copy
import json
from pathlib import Path
import sys
from statistics import mean
import zipfile
from dataclasses import replace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, HERE, Images, Model, now, sha
from dynamic_codec import correct, load_manifest, make_scene
from pack import Coder
from policy_data import partitions, train_images, train_labels, label
from policy_metrics import aggregate, check_frame, score
from reduced_dynamic import correct_reduced


def suite(policies, name):
    if name == 'basic':
        return [{'name': p if m=='original' else p+'_'+m, 'policy':p, 'mode':m}
                for p in policies for m in ('original','endpoints','initial','zero')]
    if name == 'schedule':
        return [dict(name=p+'_'+m+'_'+''.join(map(str,r)),policy=p,mode=m,refresh=r)
                for p,m,r in [('R2','initial',[1]), ('R4','initial',[1]),
                              ('R4','initial',[2]), ('R4','initial',[3]),
                              ('R4','initial',[1,3]), ('R4','endpoints',[2]),
                              ('R4','initial',[1,2,3])]]
    return json.loads(Path(name).read_text())


@torch.no_grad()
def encode(model, coder, policies, x, core, box, index, jobs=None, predictors=None, reuse=False):
    start = now()
    scene = make_scene(model, coder, x, core, box, reuse=reuse)
    setup = now()-start
    original = scene.packet
    outputs = {'L': (original, scene.state.q, dict(seconds=scene.baseline_time,
                     reconstructions=0, reason='original'))}
    if jobs is None:
        jobs = suite(policies, 'basic')
    offset = index % len(jobs)
    calls = []
    hook = model.net.g_s.register_forward_hook(lambda *_: calls.append(1))
    try:
        for job in jobs[offset:]+jobs[:offset]:
            key,mode = job['name'],job['mode']
            actor, opts, templates = policies[job['policy']]
            refresh = job.get('refresh',[])
            predictor = predictors[job['predictor']] if 'predictor' in job else None
            refiner = predictors[job['refiner']] if 'refiner' in job else None
            if 'steps' in job:
                opts = replace(opts,steps=job['steps'])
            # Give each policy a clean copy of the common baseline cache.
            # FrameCache still enforces exactly one additional trial per policy.
            variant = scene
            if reuse:
                assert scene.cache.calls==1 and len(scene.cache.params)==1
                cache = copy(scene.cache)
                cache.params = scene.cache.params.copy()
                variant = scene._replace(cache=cache)
            calls.clear()
            start = now()
            args = model.net, coder, variant, actor, opts, templates
            if mode == 'roi':
                from reduced_roi import encode_roi
                packet,q,stats = encode_roi(*args,job=job,predictor=predictor,refiner=refiner)
            elif mode == 'route':
                from reduced_route import correct_routed
                assert not refresh and predictor is not None and refiner is None
                packet, q, stats = correct_routed(*args, job=job, predictor=predictor)
            elif mode=='margin':
                from reduced_prune import correct_pruned
                assert not refresh and predictor is None and refiner is not None
                packet, q, stats = correct_pruned(*args,refiner=refiner,minimum=job.get('minimum'))
            elif mode in ('prune','blocks'):
                from reduced_prune import correct_pruned
                assert not refresh and predictor is None and refiner is None
                packet, q, stats = correct_pruned(*args,job=job if mode=='blocks' else None)
            elif mode == 'original':
                assert not refresh and predictor is None and refiner is None
                packet, q, stats = correct(*args)
            else:
                packet, q, stats = correct_reduced(*args, mode=mode, refresh=refresh, predictor=predictor,
                                                  refiner=refiner, skip_below=job.get('skip_below'))
            stats['seconds'] = setup + (now()-start)
            assert len(calls) == stats['reconstructions'], (key, len(calls), stats)
            assert len(calls) <= dict(original=opts.rounds+1,prune=opts.rounds+1,route=opts.rounds+1,
                                      endpoints=2,initial=1,zero=0,blocks=5,margin=opts.rounds+1,roi=5)[mode]+len(refresh)
            assert len(packet) <= len(original) and (q-scene.state.q).abs().max() <= 1
            assert int(q.ne(scene.state.q).sum()) <= opts.steps
            outputs[key] = packet, q, stats
    finally:
        hook.remove()
    return outputs, scene.r


def summarize(rows):
    base = {r['name']:r for r in rows if r['method']=='L'}
    summary = {}
    for key in dict.fromkeys(r['method'] for r in rows):
        group = [r for r in rows if r['method']==key]
        assert [r['name'] for r in group] == list(base)
        data = aggregate(group)
        summary[key] = data
        data.update(gain=data['target']-summary['L']['target'],
                    bg_change=data['bg']-summary['L']['bg'],
                    mean_ms=1000*mean(r['seconds'] for r in group),
                    reconstructions=mean(r['reconstructions'] for r in group),
                    max_reconstructions=max(r['reconstructions'] for r in group),
                    worse=sum(r['sse']>base[r['name']]['sse'] for r in group),
                    fallback_bytes=sum(r['reason']=='bytes' for r in group),
                    fallback_quality=sum(r['reason']=='quality' for r in group),
                    oversize=sum(r['size']>base[r['name']]['size'] for r in group))
        assert data['oversize']==0
        print(key, *(round(data[k],4) for k in ('gain','bg_change','mean_ms','reconstructions','bytes','worse')),flush=True)
    return summary


@torch.no_grad()
def run(a):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parts = partitions()
    names = dict(val=parts['val'],hold=parts['train'][583:],test=parts['test'])[a.split]
    policies = load_manifest(a.config, Path.cwd())
    assert set(policies)=={'S24','R2','R4'}
    jobs = suite(policies, a.suite)
    keys = ['L']+[job['name'] for job in jobs]
    assert len(keys)==len(set(keys)) and all(k.replace('_','').isalnum() for k in keys)
    if a.split=='test':
        assert a.lock and sha(Path(a.suite).read_bytes())==a.lock
        db,labels = Images(),zipfile.ZipFile(HERE/'inputs/gt.zip')
    else:
        db, labels = train_images(), train_labels(Path('overnight-1227/masks'))
    model = Model('L')
    coder = Coder(model)
    predictors = {}
    source_names = ['reduced_dynamic','dynamic_codec','dynamic_rounds','dynamic_spatial','policy_metrics',
                    'action_bank','template_world','pack','base','dynamic_policy','response_codec']
    if a.fast:
        from dynamic_graph import enable
        policies = {k:enable(p) for k,p in policies.items()}
        source_names.extend(['dynamic_graph','dynamic_cache'])
    for j in jobs:
        if j['mode']=='roi':
            import reduced_roi,reduced_prune
            source_names.extend(['reduced_roi','reduced_prune'])
        if j['mode']=='route':
            import reduced_route
            source_names.extend(['reduced_route','reduced_prune'])
        if j['mode']=='margin':
            import reduced_margin
            source_names.append('reduced_margin')
        if j['mode'] in ('prune','blocks','margin'):
            import reduced_prune
            source_names.append('reduced_prune')
        if 'refiner' in j:
            from reduced_delta import load_delta
            source_names.extend(['reduced_proxy','reduced_texture','reduced_delta'])
            path = Path(j['refiner'])
            assert sha(path.read_bytes())==j['refiner_sha256']
            if str(path) not in predictors:
                predictors[str(path)] = load_delta(path,DEVICE)
        if 'predictor' in j:
            from reduced_proxy import load_proxy
            source_names.append('reduced_proxy')
            path = Path(j['predictor'])
            assert sha(path.read_bytes())==j['sha256']
            if str(path) not in predictors:
                predictors[str(path)] = load_proxy(path,DEVICE)
            for k in ('reduced_texture','reduced_bands','reduced_latent','reduced_gain','reduced_split','reduced_match'):
                if k in sys.modules:
                    source_names.append(k)
    frames = a.out/'frames'
    a.out.mkdir(exist_ok=a.resume, parents=True)
    frames.mkdir(exist_ok=a.resume)
    meta = dict(split=a.split, names=names, torch=str(torch.__version__), device=DEVICE,
                gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None,
                config=json.loads(a.config.read_text()), jobs=jobs, fast=a.fast,
                sources={p.name:sha(p.read_bytes()) for p in [Path(__file__),
                    *[Path(sys.modules[k].__file__) for k in source_names]]})
    cfg = a.out/'config.json'
    if cfg.exists():
        assert meta==json.loads(cfg.read_text())
    else:
        cfg.write_text(json.dumps(meta,indent=2))
    encode(model,coder,policies,*db.read(names[:1]),0,jobs,predictors,a.fast)
    routes = [job for job in jobs if job['mode']=='route']
    if a.fast and routes:
        # A single R4 actor also executes 16- and 24-step graphs in other tiers.
        warm = [dict(routes[0],name='warm_'+k,thresholds=[],branches=[k])
                for k in ('S24','R2','R4')]
        encode(model,coder,policies,*db.read(names[:1]),0,warm,predictors,True)
    if a.fast:
        plans = {tuple(v) for j in jobs if j['mode']=='blocks' for v in j['programs']}
        if plans:
            warm = [dict(name=f'warm_{i}',mode='blocks',policy='R4',programs=[periods],
                         thresholds=[],area_power=0.) for i,periods in enumerate(sorted(plans))]
            encode(model,coder,policies,*db.read(names[:1]),0,warm,predictors,True)
    rows = []
    for i,name in enumerate(names):
        checkpoint = frames/f'{i:04d}.json'
        if checkpoint.exists():
            group = json.loads(checkpoint.read_text())
            assert [r['method'] for r in group]==keys
            for r in group:
                packet = (frames/f"{i:04d}_{r['method']}.flx").read_bytes()
                assert name==r['name'] and sha(packet)==r['sha'] and len(packet)==r['size']
            rows.extend(group)
            continue
        x,c,b = db.read([name])
        output,z = encode(model,coder,policies,x,c,b,i,jobs,predictors,a.fast)
        gt = label(labels,name)
        group = []
        decoded = {}
        energies = {}
        if any(j['mode']=='roi' for j in jobs):
            from action_bank import regions
            from types import SimpleNamespace
            from edit_world import weighted
            from search import luma
            masks = regions(SimpleNamespace(core=c,box=b))
        else:
            masks = None
        for key in keys:
            packet,q,info = output[key]
            if packet not in decoded:
                decoded[packet] = q,check_frame(coder,packet,q,z)
            expected,rec = decoded[packet]
            assert expected.equal(q)
            edits = int(q.ne(output['L'][1]).sum())
            row = score(name,key,x,c,gt,packet,rec,edits)
            row.update(info)
            if masks is not None:
                if packet not in energies:
                    error=luma(rec)-luma(x)
                    actual=(masks*error.square()[:,None]).sum((0,2,3))
                    energies[packet]=dict(roi_sse=float(weighted(actual)),core_fp32=float(actual[0]),
                                          halo_fp32=float(actual[1]),box_fp32=float(actual[2]))
                row.update(energies[packet])
            group.append(row)
            (frames/f'{i:04d}_{key}.flx').write_bytes(packet)
        tmp = checkpoint.with_suffix('.tmp')
        tmp.write_text(json.dumps(group,allow_nan=False))
        tmp.replace(checkpoint)
        rows.extend(group)
        if i==0 or (i+1)%8==0 or i+1==len(names):
            print(i+1,len(names),name,flush=True)
    (a.out/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (a.out/'summary.json').write_text(json.dumps(summarize(rows),indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--split',choices=['val','hold','test'],default='val')
    parser.add_argument('--suite',default='basic')
    parser.add_argument('--lock')
    parser.add_argument('--fast',action='store_true')
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args())
