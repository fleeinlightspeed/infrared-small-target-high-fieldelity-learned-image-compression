"""Validate six fixed quantization points. Integrate only where all curves overlap.

BD-PSNR uses PCHIP in ln(bits per pixel). The integrated result is descriptive,
uses each curve's full measured domain and does not extrapolate. No point is
dropped to repair a non-monotonic curve. Report BD-rate only when there is also
a common *target PSNR* interval. All methods include the complete file header.
"""
import argparse
from pathlib import Path
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from dynamic_controls import group, read
from verify_overnight import RESULTS, load, sha, write_table, psnr, boot_delta


POINTS = ((1.5, 'q150'), (1.25, 'q125'), (1.125, 'q1125'), (1., 'test'),
          (.875, 'q0875'), (.75, 'q075'))
METHODS = ('L', 'S24', 'R2', 'R4')


def integrate(curves):
    """All data ordered by descending quantizer width, no local reordering."""
    x = np.log(np.array([c[0] for c in curves.values()], dtype=float))
    y = np.array([c[1] for c in curves.values()], dtype=float)
    assert x.shape == y.shape and x.shape[1] >= 3 and next(iter(curves)) == 'L'
    assert np.isfinite(x).all() and np.isfinite(y).all()
    monotone = (np.diff(x) > 0).all() and (np.diff(y) > 0).all()
    out = [dict(method=k, reference='L', monotone=bool(monotone)) for k in list(curves)[1:]]
    if not monotone:
        return out
    for inverse, (u, v) in enumerate(((x, y), (y, x))):
        lo, hi = u[:, 0].max(), u[:, -1].min()
        if hi <= lo:
            continue
        # No forced equal file size at indexed points. Independent interpolation
        # for each curve inside exactly the same integration interval.
        avg = [PchipInterpolator(a, b, extrapolate=False).integrate(lo, hi)/(hi-lo)
               for a, b in zip(u, v)]
        for row, delta in zip(out, np.subtract(avg[1:], avg[0])):
            if inverse:
                row.update(target_min_db=lo, target_max_db=hi, bd_rate_pct=100*math.expm1(delta))
            else:
                row.update(bpp_min=math.exp(lo), bpp_max=math.exp(hi), bd_target_db=delta)
    return out


def validate(root, dy, name, order):
    table = root/name
    audit = load(table/'audit.json')
    manifest = root/('frozen.json' if dy == 1 else 'compact.json')
    assert audit['sha256'] == sha(manifest.read_bytes()) and audit['config'] == load(manifest)
    assert audit['config'][:3] == load(root/'compact.json')
    assert audit['source'] == load(root/'sources.json')
    assert audit['quantization'] == dy and audit['side'] == 256
    assert audit['resamples'] == 5000 and audit['seed'] == 20261227
    n = audit['images']
    assert n == 664 and audit['splits']['test']['names'] == order
    rows = group(read(table/'details.csv'))
    stats = {r['method']: r for r in read(table/'summary.csv')}
    gains = {r['method']: r for r in read(table/'contrasts.csv') if r['reference'] == 'L'}
    records = []
    for k in METHODS:
        assert [r['name'] for r in rows[k]] == order
        assert [r['target'] for r in rows[k]] == [r['target'] for r in rows['L']]
        assert all(int(r['size']) <= int(b['size']) for r, b in zip(rows[k], rows['L']))
        s, g = stats[k], gains.get(k)
        area = sum(int(r['target']) for r in rows[k])
        size = sum(int(r['size']) for r in rows[k])
        err = sum(float(r['sse']) for r in rows[k])
        bg = sum(float(r['bg']) for r in rows[k])
        assert area == 28315 and int(s['bytes']) == size
        assert math.isclose(float(s['bpp']), size*8/(n*256**2))
        assert math.isclose(float(s['target']), psnr(err, area))
        assert math.isclose(float(s['bg']), psnr(bg, n*256**2-area))
        if k != 'L':
            assert int(g['over']) == 0
            assert math.isclose(float(g['gain']), float(s['target'])-float(stats['L']['target']))
        row = dict(step=dy, run=name, method=k, images=n, frame='FLX1' if dy == 1 else 'CEL1',
                   extra_header=0 if dy == 1 else 5)
        for col in ('bytes', 'bpp', 'target', 'bg', 'full', 'edits', 'fallback_bytes',
                    'fallback_quality', 'stopped', 'unchanged'):
            row[col] = s[col]
        for col in ('gain', 'lo', 'hi', 'bg_gain', 'extra_bytes', 'rate_pct', 'shorter',
                    'over', 'better', 'same', 'worse', 'worse_1db'):
            row[col] = g[col] if g else (n if col == 'same' else 0)
        records.append(row)
    return records


def rate_change(first, second, sample):
    '''Paired measured changes when moving to the next finer quantizer.'''
    assert len(first) == len(second) == sample.shape[1] and len(first) > 1
    for before, after in zip(first, second, strict=True):
        assert (before['name'], before['target'], before['predicted']) == (
            after['name'], after['target'], after['predicted'])
    assert len({r['name'] for r in first}) == len(first)
    def pairs(key):
        return np.asarray([[float(row[key]) for row in part] for part in (first, second)])
    target, bg = pairs('sse'), pairs('bg')
    assert np.isfinite(target).all() and np.isfinite(bg).all() and (target>0).all() and (bg>0).all()
    size = pairs('size').astype(int)
    delta = size[1]-size[0]
    out = dict(images=len(first), delta_bytes=int(delta.sum()), rate_pct=100.*delta.sum()/size[0].sum(),
               shorter=int((delta<0).sum()), equal=int((delta==0).sum()), longer=int((delta>0).sum()))
    for tag, values in [('target',target), ('bg',bg), ('full',target+bg)]:
        old, new = values
        change, lo, hi = boot_delta(old, new, sample)
        out.update({tag:change,tag+'_lo':lo,tag+'_hi':hi, tag+'_better':int((new<old).sum()),
                    tag+'_same':int((new==old).sum()), tag+'_worse':int((new>old).sum())})
    drop_one = 10*np.log10((target[0].sum()-target[0])/(target[1].sum()-target[1]))
    out.update(target_delete_one_min=float(drop_one.min()),target_delete_one_max=float(drop_one.max()))
    return out


def adjacent(root, points):
    '''Descriptive check only. Keep every operating point in the main table.'''
    data = {key:group(read(root/key/'details.csv')) for _, key in POINTS}
    n = len(data['test']['L'])
    sample = np.random.default_rng(20261227).integers(n, size=(5000,n))
    stats = {(v['run'],v['method']):v for v in points}
    changes = []
    for (orig, x), (fine, y) in zip(POINTS,POINTS[1:]):
        assert orig>fine
        for method in METHODS:
            measured = rate_change(data[x][method], data[y][method], sample)
            a,b = stats[x,method], stats[y,method]
            for col in ('target','bg','full'):
                assert math.isclose(measured[col],float(b[col])-float(a[col]),abs_tol=1.e-9)
            assert measured['delta_bytes'] == int(b['bytes'])-int(a['bytes'])
            changes.append(dict(method=method, coarse=orig, fine=fine, **measured))
    return changes


def run(root, out):
    assert tuple(r['name'] for r in load(root/'compact.json')) == METHODS[1:]
    order = load(root/'test/audit.json')['splits']['test']['names']
    points = [r for dy, name in POINTS for r in validate(root, dy, name, order)]
    curves = {k: tuple([float(r[col]) for r in points if r['method'] == k]
                       for col in ('bpp', 'target')) for k in METHODS}
    means = integrate(curves)
    out.mkdir(exist_ok=True, parents=True)
    write_table(out/'points.csv', points)
    write_table(out/'pchip.csv', means)
    write_table(out/'adjacent.csv', adjacent(root, points))
    for row in means:
        print(row['method'], 'BD-PSNR', row.get('bd_target_db', 'undefined'),
              'BD-rate', row.get('bd_rate_pct', 'undefined'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=RESULTS/'dynamic-1227')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run(args.root, args.out or args.root/'rates')
