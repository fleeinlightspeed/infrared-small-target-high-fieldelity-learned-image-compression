"""Measure the shipped replay module with one encoder per fresh process.

Fixed-shape live detection/encoding and mixed-size user budgets with stored
predictions are deliberately separate. The second run tests graph retention.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


MODES = ('L','S24','R2','R4')


def one(a):
    import torch
    from check_dynamic_release import load, read, sha
    from bench_transform import capture, validate
    from stepcheck_dynamic import inputs
    c,_,_ = load(a.package)
    import dynamic_backbone as fast
    assert Path(fast.__file__).resolve() == a.package.resolve()/'src/dynamic_backbone.py'
    index = (a.package/'SHA256SUMS').read_bytes()
    assert sha(index) == '726567e1da326fc15df8bd748c3da7450b32aa35ad1fc5b2313d1d3f6cf34fd9'
    source = [Path(__file__)] + [Path(sys.modules[k].__file__) for k in
        ('dynamic_backbone','check_dynamic_release','bench_transform','stepcheck_dynamic')]
    key = a.one
    tag = 'S24' if key == 'L' else key
    meta = read(a.reference/'config.json')
    assert meta['dy'] == 1 and meta['split']=='test' and len(meta['names'])==664
    session = fast.ReplayedEncoder(method=tag, msh_cache=None if a.mixed else a.msh_cache)
    records = []
    jobs = []
    if a.mixed:
        assert key != 'L'
        tests = read(a.parity/'steps.json')['tests']
        cache = {}
        for r in tests:
            if r['method'] != key or r['fast']:
                continue
            side, name = r['side'], r['name']
            if name not in cache:
                cache[name] = inputs(a.inputs,side,name)
            png, mask, blank = cache[name]
            jobs.append((r, png, blank if r['empty'] else mask, r['steps']))
        assert len(jobs)==68
    else:
        ref = {(r['method'],r['name']):r for r in read(a.reference/'rows.json')}
        with zipfile.ZipFile(a.inputs/'raw.zip') as z:
            for name in [meta['names'][1]]+meta['names'][::8]:
                jobs.append((dict(name=name,side=256,empty=False),z.read(name),None,0 if key=='L' else None))
        assert len(jobs)==84
    for idx,(r,png,mask,steps) in enumerate(jobs):
        packet, info, stats = capture(c,session,png,mask,steps,r['side'])
        assert sha(packet)==info['sha256']
        if a.mixed:
            assert all(info[k]==v for k,v in r.items() if k not in ('method','name','empty','fast'))
        else:
            validate(ref,key,r['name'],info)
        stats.update(full_allocated=torch.cuda.max_memory_allocated(),full_reserved=torch.cuda.max_memory_reserved(),
                     steady=torch.cuda.memory_allocated())
        records.append(dict(name=r['name'],empty=r['empty'],info=info,**stats))
    if a.mixed:
        for side in (256,512):
            png,mask,_ = cache[next(r['name'] for r,_,_,_ in jobs if r['side']==side)]
            for invalid in (-1,33,1.5,True):
                try:
                    session.compress(png,mask,steps=invalid)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Accepted an invalid budget')
    result = dict(method=key,mixed=a.mixed,pid=os.getpid(),release=sha(index),
                  environment=c.current(),reference=meta['config_sha256'],
                  errors_checked=8 if a.mixed else 0,source={p.name:sha(p.read_bytes()) for p in source},
                  graphs=session.graph_info(),records=records)
    file = a.out/(key+('_mixed' if a.mixed else '_fixed')+'.json')
    tmp = file.with_suffix('.part')
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(file)
    print(file.stem,len(records),'max allocated',
          round(max(r['allocated'] for r in records)/2**20,1),'MiB',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('package','reference','msh-cache','parity','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--one',choices=MODES)
    p.add_argument('--mixed',action='store_true')
    args = p.parse_args()
    if args.one:
        one(args)
    else:
        args.out.mkdir(exist_ok=True)
        for mode in MODES:
            for mixed in ([False] if mode=='L' else [False,True]):
                if not (args.out/(mode+('_mixed' if mixed else '_fixed')+'.json')).exists():
                    cmd=[sys.executable,'-u',__file__,*sys.argv[1:],'--one',mode]
                    subprocess.run(cmd+(['--mixed'] if mixed else []),check=True)
