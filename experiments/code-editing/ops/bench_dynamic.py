"""Alternating within-image encoder benchmark with packet-level parity checks."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, Model, now, sha
from codec_env import current
from dynamic_codec import correct, load_manifest, make_scene
from dynamic_geometry import NativeCoder
from dynamic_graph import enable
from pack import Coder
from policy_data import partitions, train_images


@torch.no_grad()
def run(a):
    # All examples are non-test inputs. No annotation files are opened.
    p = partitions()
    names = (p['val']+p['train'][583:])[:a.count]
    warm = p['train'][:a.warmup]
    assert not set(names+warm)&set(p['test'])
    db = train_images()
    methods = load_manifest(a.config,a.root,validation=True)
    model = Model('L')
    coder = Coder(model)
    policies = {}
    for key,item in methods.items():
        policies[key] = {'original':(item,False),'reuse':(item,True)}
        if item[1].mode=='dynamic' and not a.no_graph:
            replay = enable(item)
            policies[key].update(graph=(replay,False),both=(replay,True))
    a.out.mkdir(parents=True,exist_ok=False)
    names_by_model = [(method,label) for method,options in policies.items() for label in options]
    begin = time.monotonic()
    records = []
    for i,name in enumerate(warm+names):
        x,core,box = db.read([name])
        expected = {}
        offset = i%len(names_by_model)
        for method,label in names_by_model[offset:]+names_by_model[:offset]:
            (agent,opts,templates),reuse = policies[method][label]
            start = now()
            scene = make_scene(model,coder,x,core,box,reuse=reuse)
            packet,q,info = correct(model.net,coder,scene,agent,opts,templates)
            elapsed = now()-start
            assert len(packet)<=len(scene.packet)
            side = (scene.packet,packet,q,info['reason'],info['planned'],info['actor_calls'])
            if method in expected:
                old = expected[method]
                assert old[:2]==side[:2] and old[2].equal(q) and old[3:]==side[3:],(name,method,label)
            else:
                expected[method] = side
            if i>=a.warmup:
                records.append(dict(name=name,method=method,path=label,bytes=len(packet),sha=sha(packet),
                                    base_sha=sha(scene.packet),ms=1000*elapsed,reason=info['reason'],
                                    calls=info['actor_calls'],reconstructions=info['reconstructions']))
        if i==0 or (i+1)%16==0:
            print(i+1,name,round(time.monotonic()-begin,2),'s',flush=True)
    meta = dict(names=names,warm=warm,config=json.loads(a.config.read_text()),env=current(),
                seconds=time.monotonic()-begin,peak=torch.cuda.max_memory_allocated() if DEVICE=='cuda' else 0,
                files={Path(f).name:sha(Path(f).read_bytes()) for f in [__file__,*[sys.modules[m].__file__ for m in
                       ('dynamic_policy','dynamic_graph','dynamic_cache','dynamic_geometry','dynamic_codec',
                        'dynamic_extend','dynamic_spatial','dynamic_sensitivity',
                        'dynamic_feedback','dynamic_rounds','response_policy','pack','base')]]})
    meta['capture'] = {k:dict(seconds=v['both'][0][0].setup_seconds,graphs=len(v['both'][0][0].graphs))
                       for k,v in policies.items() if 'both' in v}
    meta['summary'] = {}
    for method,label in names_by_model:
        ms = np.array([r['ms'] for r in records if (r['method'],r['path'])==(method,label)])
        result = dict(mean=ms.mean(),median=np.median(ms),p95=np.percentile(ms,95))
        meta['summary'][method+'_'+label] = result
        print(method,label,*[round(v,2) for v in result.values()],flush=True)
    (a.out/'summary.json').write_text(json.dumps(meta,indent=1))
    (a.out/'rows.json').write_text(json.dumps(records))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--no-graph',action='store_true')
    p.add_argument('--count',type=int,default=80)
    p.add_argument('--warmup',type=int,default=3)
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    run(p.parse_args())
