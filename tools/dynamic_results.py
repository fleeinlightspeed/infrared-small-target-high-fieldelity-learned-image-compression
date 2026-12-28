"""Audit complete frames and recompute image-paired dynamic-policy comparisons.

The GPU evaluator already decodes each distinct stream and checks both integer arrays.
This independent check needs Python 3.10+ and NumPy, without torch or images.
"""
import argparse
import json
import math
from pathlib import Path
import struct

import numpy as np

from verify_overnight import (ROOT, RESULTS, PIXELS, anchor, array, check_names, compare,
                              hyper, load, psnr, sha, structure, summary, write_table)


def parse_hyper(data, dy, side):
    if dy != 1:
        assert data[:4] == b'CEL1' and struct.unpack_from('>fb', data, 4) == (dy, 0)
        data = b'FLX1'+data[9:]
    if side==256:
        return hyper(data)
    head = struct.Struct('>4s6I')
    tag,h,w,zh,zw,nhead,nz = head.unpack_from(data)
    assert (tag,h,w,zh,zw)==(b'FLX1',512,512,8,8)
    pos = head.size+nhead
    assert nhead>0 and nz>0 and pos+nz<len(data)
    return data[pos:pos+nz]


def audit_one(root, name, rows, cfg, dy, side):
    base = rows[0]
    assert list(cfg) == [r['method'] for r in rows]
    assert base['method']=='L' and base['edits']==0 and base['reason']=='original'
    prefix = root/'frames'/Path(name).stem
    assert rows==load(prefix.with_suffix('.json'))
    for r in rows:
        method = r['method']
        assert r['name']==name and r['predicted']==base['predicted'] and r['target']==base['target']
        assert 0<r['size']<=base['size'] and 0<=r['target']<side*side
        assert all(0<=r[k]<math.inf for k in ('sse','bg','pred_sse'))
        assert (r['sse']>0)==(r['target']>0) and r['bg']>0
        assert structure(r)==structure(base)
        assert sum(o['area'] for o in r['objects'])==r['target']
        assert all(o['area']>0 and o['sse']>=0 for o in r['objects'])
        assert math.isclose(sum(o['sse'] for o in r['objects']),r['sse'],rel_tol=1e-9)
        data = prefix.with_name(prefix.name+'_'+method+'.flx').read_bytes()
        assert sha(data)==r['sha'] and len(data)==r['size']
        if method=='L':
            z = parse_hyper(data,dy,side)
            continue
        assert parse_hyper(data,dy,side)==z
        spec = cfg[method]
        budget = spec.get('steps',16)
        mode = spec.get('mode','dynamic')
        assert 0<=r['edits']<=r['attempted']<=r['planned']<=budget<=32
        assert r['probes']==0
        assert r['image_backward']==r['passes']*int(spec.get('derivative','none')!='none')
        assert r['rate_backward']==r['passes']*int(spec.get('derivative')=='both')
        assert r['reason'] in ('accepted','bytes','quality','stop')
        assert 0<=r['passes']<=spec.get('rounds',1) and r['calibrator_calls']==r['passes']
        assert r['planned']<=r['decisions']<=budget
        calls = r['actor_calls']
        assert calls == (0 if mode=='rule' else r['decisions'] if mode=='teacher' else r['passes'])
        assert r['risk_calls']<=calls
        f = r.get('feedback_calls',0)
        assert 0<=f<=spec.get('max_feedback',1)
        if not spec.get('feedback'):
            assert f==0
        assert r['passes']+f<=r['reconstructions']<=r['passes']+f+1
        if r['attempted']:
            assert r['selected_earlier']==(r['attempted']<r['planned'])
        if r['reason']=='accepted':
            assert r['trial_bytes']==r['size'] and r['edits']==r['attempted']>0
            assert r['sha']!=base['sha'] and r['guard_delta']<0
            assert r['sse']+r['bg'] <= 1.0101*(base['sse']+base['bg'])
        else:
            assert r['edits']==0
            if r['reason']=='bytes':
                assert r['trial_bytes']>base['size']
            else:
                assert r['trial_bytes']==0
            assert all(r[k]==base[k] for k in ('sha','luma_sha','objects','sse','bg','pred_sse'))
    return len(z)


def verify(root,weights=None,lock=None):
    meta = load(root/'config.json')
    if meta['split'] in ('val','hold','test'):
        check_names(meta)
    elif meta['split']=='fit':
        assert meta['names']==load(RESULTS/'seq32/split.json')['train'][:len(meta['names'])]
        assert len(meta['names'])<=583
    else:
        assert meta['split'] in ('SIRST','IRSTD-1K','native2') and meta['size']==512
        if meta['split']=='SIRST':
            assert len(meta['names'])==34
        else:
            f = ROOT/'experiments/code-editing/inputs/native'/('train.txt' if meta['split']=='native2' else 'test.txt')
            assert sha(f.read_bytes())==meta['inputs'][f.name] and meta['names']==f.read_text().splitlines()
        assert len(meta['names'])==len(set(meta['names'])) and not meta['shared']
    if lock:
        assert sha(lock.read_bytes())==meta['config_sha256'] and load(lock)==meta['config']
    if meta['split'] in ('test','SIRST','IRSTD-1K'):
        assert lock and not meta['shared']
    cfg = dict(L={})
    for e in meta['config']:
        key = e['name']
        assert key not in cfg and key!='A' and key.replace('_','').isalnum()
        cfg[key] = e['config']
        for k in ('weights','templates','world_weights'):
            if k in e:
                digest = e[k+'_sha256']
                p = Path(e[k])
                assert len(digest)==64 and not p.is_absolute() and '..' not in p.parts
                if weights:
                    assert sha((weights/p).read_bytes())==digest,e[k]
    side = meta.get('size',256)
    rows,stats = load(root/'rows.json'),load(root/'summary.json')
    n = len(cfg)
    assert len(rows)==n*len(meta['names'])
    for i,name in enumerate(meta['names']):
        assert Path(name).name==name
        audit_one(root,name,rows[i*n:(i+1)*n],cfg,meta['dy'],side)
    groups = {k:rows[i::n] for i,k in enumerate(cfg)}
    for k,g in groups.items():
        s = stats[k]
        assert len(g)==s['images'] and sum(r['size'] for r in g)==s['bytes']
        for metric,area,err in [('target',sum(r['target'] for r in g),sum(r['sse'] for r in g)),
                                ('bg',sum(side*side-r['target'] for r in g),sum(r['bg'] for r in g))]:
            assert math.isclose(s[metric],psnr(err,area),abs_tol=1e-9)
    return meta,groups


def describe(scope,k,group,shared,side):
    result = summary(scope,k,group)
    if side!=256:
        n = len(group)*side*side
        err,bg = array(group,'sse').sum(),array(group,'bg').sum()
        result.update(bpp=8*result['bytes']/n,bg=psnr(bg,n-result['target_px']),full=psnr(err+bg,n))
    for field in ('attempted','actor_calls','calibrator_calls','decisions','risk_calls',
                  'feedback_calls','prefix_evaluations'):
        if field in group[0]:
            result[field] = array(group,field).mean()
    if shared:
        for key in tuple(result):
            if key.startswith('seconds_'):
                del result[key]
    return result


def paired(scope,ref,k,a,b,sample):
    assert [r['name'] for r in a]==[r['name'] for r in b]
    assert [r['target'] for r in a]==[r['target'] for r in b]
    if min(r['target'] for r in a)>0:
        return compare(scope,ref,k,a,b,sample)
    # A negative image has no per-image target PSNR. Keep it in file and background totals.
    keep = [i for i,r in enumerate(a) if r['target']]
    assert keep
    with np.errstate(divide='ignore',invalid='ignore'):
        stat = compare(scope,ref,k,a,b,sample)
    delta = 10*np.log10(array(a,'sse')[keep]/array(b,'sse')[keep])
    stat.update(median_gain=np.median(delta),p05_gain=np.percentile(delta,5),
                min_gain=delta.min(),worse_1db=sum(delta < -1),same=sum(delta==0),
                empty=len(a)-len(keep))
    return stat

def report(a):
    chunks = [verify(p,a.weights,a.lock) for p in a.dirs]
    first = chunks[0][0]
    assert all(all(m[k]==first[k] for k in ('dy','config','shared','source')) for m,_ in chunks)
    groups = {k:sum((g[k] for _,g in chunks),[]) for k in chunks[0][1]}
    names = [r['name'] for r in groups['L']]
    assert len(set(names))==len(names)
    if a.anchor:
        assert len(chunks)==1 and first['split']=='test' and first['dy']==1
        groups['A'] = anchor(names)
        chunks[0][1]['A'] = groups['A']
    out = a.out
    out.mkdir(exist_ok=True,parents=True)
    scopes = [(m['split']+('_' if m['split'][-1].isdigit() else '')+str(len(m['names'])),g) for m,g in chunks]
    if len(scopes)>1:
        scopes.insert(0,('both'+str(len(names)),groups))
    stat,paired_rows = [],[]
    refs = list(dict.fromkeys(['L',*a.reference]))
    for scope,g in scopes:
        n = len(g['L'])
        sample = np.random.default_rng(20261227).integers(0,n,(a.resamples,n))
        stats = {k:describe(scope,k,x,first['shared'],first.get('size',256)) for k,x in g.items()}
        stat.extend(stats.values())
        for ref in refs:
            for k in g:
                if k==ref:
                    continue
                pair = paired(scope,ref,k,g[ref],g[k],sample)
                paired_rows.append(pair)
                if ref=='L' and scope==scopes[0][0]:
                    s = stats[k]
                    print(f"{scope} {k:13} {pair['gain']:+.4f} [{pair['lo']:.3f},{pair['hi']:.3f}] "
                          f"bg {pair['bg_gain']:+.5f} bytes {pair['extra_bytes']:+} "
                          f"fb {s.get('fallback_bytes',0)}+{s.get('fallback_quality',0)} "
                          f"edits {s.get('edits',0):.2f} ms {s.get('seconds_mean_ms',0):.1f}")
    write_table(out/'summary.csv',stat)
    write_table(out/'contrasts.csv',paired_rows)
    write_table(out/'details.csv',[{k:v for k,v in r.items() if k!='objects'}
                                   for rs in zip(*groups.values()) for r in rs])
    write_table(out/'instances.csv',[dict(name=r['name'],method=k,**o)
                                     for k,g in groups.items() for r in g for o in r['objects']])
    catalog = dict(images=len(names),frames=len(names)*(len(groups)-int(a.anchor)),
                   side=first.get('size',256),inputs=first.get('inputs'),quantization=first['dy'],resamples=a.resamples,seed=20261227,
                   config=first['config'],sha256=first['config_sha256'],source=first['source'],
                   splits={s['split']:dict(names=s['names'],runtime=load(p/'runtime.json'),
                                 files={f:sha((p/f).read_bytes()) for f in
                                        ('config.json','rows.json','summary.json','runtime.json')})
                           for p,(s,_) in zip(a.dirs,chunks)})
    (out/'audit.json').write_text(json.dumps(catalog,indent=1)+'\n')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dirs',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',nargs='*',default=[])
    p.add_argument('--weights',type=Path)
    p.add_argument('--lock',type=Path)
    p.add_argument('--anchor',action='store_true')
    p.add_argument('--resamples',type=int,default=5000)
    report(p.parse_args())
