"""Verify aligned response-policy packets and compute pooled, paired results.

Only numpy and the standard library are required. Does not use or decode the
source images. The GPU evaluator separately checks actual integer round trips.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
PIXELS = 256**2
FRAME = struct.Struct('>4s6I')


def load(path):
    return json.loads(path.read_text())


def write_table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f, keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def hyper(frame):
    tag,h,w,zh,zw,nhead,nz = FRAME.unpack_from(frame)
    assert (tag,h,w,zh,zw)==(b'FLX1',256,256,4,4)
    start = FRAME.size+nhead
    assert nhead>0 and nz>0 and start+nz<len(frame)
    return frame[start:start+nz]


def check_names(meta):
    test = (ROOT/'experiments/code-editing/inputs/test.txt').read_text().splitlines()
    split = load(RESULTS/'seq32/split.json')
    train, val = split['train'], split['val']
    assert len(test)==664 and len(train)==647 and len(val)==16
    assert len(set(test+train+val))==1327
    expected = dict(train=train[:583], hold=train[583:], val=val, test32=test[:32], test=test)
    names = meta['names']
    assert names and names==expected[meta['split']][:len(names)]
    if meta['split']=='test':
        assert len(names)==664 and not meta['shared']


def structure(row):
    return [(o['id'],o['area'],o['missed']) for o in row['objects']]


def verify_image(root, rows, configs):
    base = rows[0]
    assert list(configs)==[r['method'] for r in rows] and base['method']=='L'
    assert base['edits']==0 and base['reason']=='original'
    name = base['name']
    stem = Path(name).stem
    assert rows == load(root/'frames'/(stem+'.json'))
    for r in rows:
        method = r['method']
        assert r['name']==name and r['target']==base['target'] and r['predicted']==base['predicted']
        assert 0 < r['size'] <= base['size']
        assert 0 < r['target'] < PIXELS
        assert all(0 < r[x] < math.inf for x in ('sse','bg'))
        assert 0 <= r['pred_sse'] < math.inf and r['predicted']>=0
        assert structure(r)==structure(base)
        assert sum(o['area'] for o in r['objects'])==r['target']
        assert all(o['area']>=1 and o['sse']>=0 for o in r['objects'])
        assert math.isclose(sum(o['sse'] for o in r['objects']),r['sse'],rel_tol=1e-9)
        packet = (root/'frames'/(stem+'_'+method+'.flx')).read_bytes()
        assert sha(packet)==r['sha'] and len(packet)==r['size']
        if method=='L':
            z = hyper(packet)
            continue
        assert hyper(packet)==z
        if configs[method].get('world')=='search':
            assert method=='Z16' and configs[method]==dict(world='search',steps=16,direct=16,
                                                            saving=8,price=.3,full=.002,allow=0)
            assert 0<=r['edits']<=r['planned']<=r['passes']<=16
            assert r['measured']==1+25*r['passes']
            assert r['probes']==24*r['passes'] and 0<=r['trials']<=12
            assert r['reconstructions']==1+r['passes'] and r['image_backward']==r['passes']
            if r['edits']:
                assert r['trials'] and r['objective_change']<0 and r['sha']!=base['sha']
            else:
                assert r['sha']==base['sha']
            continue
        budget = configs[method].get('steps',16)
        assert 0<=r['edits']<=r['attempted']<=r['planned']<=budget<=32
        if 'path_edits' in r:
            assert r['attempted']<=r['path_edits']<=r['planned']
            assert r['selected_earlier']==(r['attempted']<r['path_edits'])
            if configs[method].get('max_passes',0):
                assert r['passes']<=configs[method]['max_passes']
            if configs[method].get('world')=='conv':
                assert r['image_backward']==r['rate_backward']==0
                if not configs[method].get('refine'):
                    assert r['probes']==0
            if configs[method].get('refine') and r['passes']:
                assert r['passes']==1
                assert r['probes']==configs[method]['refine']+configs[method].get('refine_saving',2)
        assert r['reason'] in ('accepted','bytes','quality','stop')
        if r['reason']=='accepted':
            assert r['trial_bytes']==r['size'] and r['edits']==r['attempted']>0
            assert r['sha']!=base['sha'] and r['guard_delta']<0
            assert r['sse']+r['bg'] <= 1.0101*(base['sse']+base['bg'])
        else:
            assert r['edits']==0
            if r['reason']=='bytes':
                assert r['trial_bytes']>base['size']
            assert all(r[k]==base[k] for k in ('sha','objects','sse','bg','pred_sse'))
    return len(z)


def load_run(root, weights_root=None):
    meta = load(root/'config.json')
    check_names(meta)
    configs = {'L':{}}
    for entry in meta['config']:
        key = entry['name']
        assert key not in configs and key!='A' and key.replace('_','').isalnum()
        configs[key] = entry['config']
        for field in ('weights','selector','templates','world_weights'):
            if entry.get(field):
                digest = entry[field+'_sha256']
                assert len(digest)==64
                if weights_root:
                    path = Path(entry[field])
                    assert not path.is_absolute() and '..' not in path.parts
                    assert sha((weights_root/path).read_bytes())==digest
    stats = load(root/'summary.json')
    rows = load(root/'rows.json')
    n = len(configs)
    assert len(rows)==n*len(meta['names'])
    for i,name in enumerate(meta['names']):
        image = rows[i*n:(i+1)*n]
        assert image[0]['name']==name
        verify_image(root, image, configs)
    groups = {key:rows[i::n] for i,key in enumerate(configs)}
    for key,group in groups.items():
        s = stats[key]
        assert len(group)==s['images'] and sum(r['size'] for r in group)==s['bytes']
        assert math.isclose(s['target'], psnr(sum(r['sse'] for r in group),
                                              sum(r['target'] for r in group)),abs_tol=1e-9)
    return meta,groups


def anchor(names):
    # Same 4090 A, in the published test order. The 3090 A has a different length.
    with (RESULTS/'budget664/details.csv').open(encoding='utf-8-sig') as f:
        data = [r for r in csv.DictReader(f) if r['label']=='A']
    assert len(data)==664 and sum(int(r['bytes']) for r in data)==570583
    obj = {r['name']:[] for r in data}
    with (RESULTS/'budget664/instances.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['label']=='A':
                area = int(r['area'])
                obj[r['name']].append(dict(id=int(r['obj']),area=area,
                                           missed=r['hit']=='0',sse=float(r['mse'])*area))
    assert [r['name'] for r in data[:len(names)]]==names
    return [dict(name=r['name'],method='A',size=int(r['bytes']),target=int(r['target_px']),
                 sse=float(r['target_sse']),bg=float(r['bg_sse']),objects=obj[r['name']],
                 sha=r['sha'], luma_sha=r['luma_sha']) for r in data[:len(names)]]


def psnr(err, pixels):
    return float(10*np.log10(255**2*pixels/err)) if pixels and err>0 else None


def array(rows, key, default=0):
    return np.array([r.get(key,default) for r in rows])


def summary(scope, method, rows):
    n = len(rows)
    err, bg, size, target = [array(rows,k).sum() for k in ('sse','bg','size','target')]
    out = dict(scope=scope, method=method, images=n, target_px=target, bytes=size,
               bpp=size*8/(n*PIXELS), target=psnr(err,target), bg=psnr(bg,n*PIXELS-target),
               full=psnr(err+bg,n*PIXELS))
    objects = [o for r in rows for o in r['objects']]
    for label, data in [('instance',objects),('small',[o for o in objects if o['area']<=16]),
                        ('miss',[o for o in objects if o['missed']])]:
        out[label+'_n'] = len(data)
        out[label] = psnr(sum(o['sse']/o['area'] for o in data),len(data))
    if method!='A':
        out['predicted'] = psnr(array(rows,'pred_sse').sum(),array(rows,'predicted').sum())
        for k in ('edits','planned','probes','passes'):
            out[k] = array(rows,k).mean()
        for k in ('reconstructions','image_backward','rate_backward','path_edits','selected_earlier'):
            if k in rows[0]:
                out[k] = array(rows,k).mean()
        if 'trials' in rows[0]:
            out['additional_packet_encodes'] = array(rows,'trials').mean()
        elif 'trial_bytes' in rows[0]:
            out['additional_packet_encodes'] = (array(rows,'trial_bytes')>0).mean()
        out.update(fallback_bytes=sum(r['reason']=='bytes' for r in rows),
                   fallback_quality=sum(r['reason']=='quality' for r in rows),
                   stopped=sum(r['reason']=='stop' for r in rows),
                   unchanged=sum(r['edits']==0 for r in rows))
        for k in ('seconds','decode_seconds','verify_seconds'):
            if all(r.get(k) is not None for r in rows):
                value = array(rows,k)*1000
                out[k+'_mean_ms'] = value.mean()
                out[k+'_median_ms'], out[k+'_p95_ms'] = np.percentile(value,[50,95])
    return out


def boot_delta(x,y,sample):
    # Transform sums of paired SSE. Never average per-image PSNR differences.
    vals = 10*np.log10(x[sample].sum(1)/y[sample].sum(1))
    return 10*np.log10(x.sum()/y.sum()), *np.percentile(vals,[2.5,97.5])


def compare(scope, reference, method, before, after, sample):
    a,b = array(before,'sse'), array(after,'sse')
    bg0,bg1 = array(before,'bg'),array(after,'bg')
    size0,size1 = array(before,'size'),array(after,'size')
    gain,lo,hi = boot_delta(a,b,sample)
    bg_gain,bg_lo,bg_hi = boot_delta(bg0,bg1,sample)
    obj0,obj1 = [[sum(o['sse']/o['area'] for o in r['objects']) for r in rows]
                 for rows in (before,after)]
    ins,ins_lo,ins_hi = boot_delta(np.array(obj0),np.array(obj1),sample)
    per_image = 10*np.log10(a/b)
    return dict(scope=scope,reference=reference,method=method,images=len(a),gain=gain,lo=lo,hi=hi,
                target_sse_pct=100*(b.sum()/a.sum()-1),instance_gain=ins,
                instance_lo=ins_lo,instance_hi=ins_hi,bg_gain=bg_gain,bg_lo=bg_lo,bg_hi=bg_hi,
                full_gain=10*np.log10((a+bg0).sum()/(b+bg1).sum()),extra_bytes=(size1-size0).sum(),
                rate_pct=100*(size1.sum()/size0.sum()-1),over=sum(size1>size0),shorter=sum(size1<size0),
                better=sum(b<a),same=sum(a==b),worse=sum(b>a),
                median_gain=np.median(per_image),p05_gain=np.percentile(per_image,5),
                min_gain=per_image.min(),worse_1db=sum(per_image < -1))


def check_sources(recorded, model_source=None):
    """Match exact sources, permitting a verified whitespace-only Git cleanup."""
    ce = ROOT/'experiments/code-editing'
    audit = {}
    for name, digest in recorded.items():
        assert Path(name).name==name
        files = [ce/path/name for path in ['ops','src','lib','lib/codec','lib/models']]
        match = [p for p in files if p.is_file() and sha(p.read_bytes())==digest]
        if match:
            audit[name] = dict(original=digest,git=digest)
            continue
        assert name in ('flic.py','tca.py','entropy_models.py') and model_source is not None,name
        original = (model_source/name).read_bytes()
        assert sha(original)==digest,name
        local = (ce/'lib/models'/name).read_bytes()
        clean = b'\n'.join(t.rstrip(b' \t') for t in original.split(b'\n')).rstrip(b'\n')+b'\n'
        assert local==clean and ast.dump(ast.parse(original))==ast.dump(ast.parse(local)),name
        audit[name] = dict(original=digest,git=sha(local),whitespace_only=True)
    return audit


def report(roots, out, references, weights_root=None, frozen=None, model_source=None):
    if not __debug__:
        raise ValueError('Verification requires Python assertions')
    groups, meta, sources = {}, [], []
    for root in roots:
        info, current = load_run(root, weights_root)
        if frozen is not None:
            assert info['split']=='test'
            if not meta:
                assert info['config']==load(frozen) and info['config_sha256']==sha(frozen.read_bytes())
            else:
                assert list(current)==['L','Z16']
                assert info['reference']==sha((roots[0]/'config.json').read_bytes())
            sources.append(check_sources(info['source'],model_source))
        if meta:
            assert (info['names'],info['split'])==(meta[0]['names'],meta[0]['split'])
            for left,right in zip(groups['L'],current.pop('L')):
                assert all(left[k]==right[k] for k in ('name','size','sha','sse','bg','objects'))
        assert not set(current).intersection(groups)
        groups.update(current)
        meta.append(info)
    names = meta[0]['names']
    split = meta[0]['split']
    ranges = {split:slice(None)}
    if split in ('test','test32'):
        groups = {'A':anchor(names), **groups}
        assert all(structure(a)==structure(b) for a,b in zip(groups['A'],groups['L']))
        if split=='test':
            ranges = dict(all664=slice(None),first32=slice(32),rest632=slice(32,None))
            orig = summary('all664','L',groups['L'])
            assert [orig[k] for k in ('target_px','instance_n','small_n','miss_n')]==[28315,945,368,18]
    comparisons, totals = [], []
    for scope,span in ranges.items():
        n = len(names[span])
        sample = np.random.default_rng(1729).integers(n,size=(5000,n),dtype=np.int32)
        for key,rows in groups.items():
            totals.append(summary(scope,key,rows[span]))
            for ref in dict.fromkeys(['L','A',*references]):
                if ref==key or ref not in groups or key=='A':
                    continue
                paired = compare(scope,ref,key,groups[ref][span],rows[span],sample)
                comparisons.append(paired)
                if ref=='L':
                    assert paired['over']==0
                    print(f"{scope} {key} {paired['gain']:+.4f} dB "
                          f"[{paired['lo']:+.4f}, {paired['hi']:+.4f}], "
                          f"{paired['extra_bytes']:+} bytes, {paired['worse']} worse",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    write_table(out/'summary.csv',totals)
    write_table(out/'paired.csv',comparisons)
    flat, instances = [], []
    for key,rows in groups.items():
        if key=='A':
            continue
        for r in rows:
            flat.append({k:v for k,v in r.items() if k!='objects'})
            for o in r['objects']:
                instances.append(dict(name=r['name'],method=key,**o))
    write_table(out/'details.csv',flat)
    write_table(out/'objects.csv',instances)
    (out/'manifests.json').write_text(json.dumps(meta,indent=1))
    if sources:
        (out/'source_audit.json').write_text(json.dumps(sources,indent=1))
    print('Verified',sum(len(m['names'])*(1+len(m['config'])) for m in meta),
          'FLX1 packets, paired bootstrap n=5000 seed=1729')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--reference',action='append',default=[])
    p.add_argument('--weights-root',type=Path)
    p.add_argument('--frozen',type=Path,help='Also require exact test manifest and matching source files')
    p.add_argument('--model-source',type=Path,help='Original lib/models sources with trailing whitespace')
    a = p.parse_args()
    report(a.runs,a.out,a.reference,a.weights_root,a.frozen,a.model_source)
