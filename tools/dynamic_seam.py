"""Average the changes in oriented contrast errors at and near box boundaries."""
import argparse
from pathlib import Path

import numpy as np

from dynamic_controls import read, group
from verify_overnight import RESULTS, check_sources, load, write_table


def statistics(deltas, counts, radius, weights):
    """Estimate pooled changes and differences with identical resampled image IDs."""
    assert deltas.shape == (len(counts), 2*radius+1) and radius >= 1
    assert weights.shape[1] == len(counts) and (counts >= 0).all()
    central = deltas[:, radius]
    immediate = deltas[:, [radius-1, radius+1]].mean(axis=1)
    nearby = (deltas.sum(axis=1) - central)/(2*radius)
    data = np.column_stack((counts, central, immediate, nearby, central-immediate, central-nearby))
    sums = np.vstack((data.sum(axis=0), weights @ data))
    assert (sums[:, 0] > 0).all() and np.isfinite(sums).all()
    averages = sums[:, 1:] / sums[:, :1]
    estimates = {}
    for k, vector in zip(('center', 'nearest', 'neighbors', 'excess_nearest', 'excess_neighbors'),
                         averages.T, strict=True):
        estimates[k] = vector[0]
        estimates[k+'_lo'], estimates[k+'_hi'] = np.quantile(vector[1:], [.025, .975])
    return estimates


def audit(raw, table, out):
    meta = load(raw/'info.json')
    check_sources(meta['source'])
    current = load(table/'audit.json')
    assert meta['config'] == current['sha256'] and meta['rows'] == current['splits']['test']['files']['rows.json']
    names = meta['names']
    assert names == current['splits']['test']['names'] and len(names) == 664
    assert meta['methods'] == ['L','S24','R2','R4']
    detections = group(read(table/'detection_by_image.csv'))
    records = group(read(table/'details.csv'))
    measurements = []
    for i, n in enumerate(names):
        chunk = load(raw/(Path(n).stem+'.json'))
        sizes, same_bytes = {}, {}
        for method, r in zip(meta['methods'], chunk, strict=True):
            det, original = detections[method][i], records[method][i]
            assert r['name'] == n == det['name'] == original['name']
            assert r['method'] == method and r['sha'] == det['sha'] == original['sha']
            assert r['luma_sha'] == original['luma_sha']
            p = r['profile']
            assert p == same_bytes.setdefault(r['sha'], p)
            assert p['all0']['n'] == int(det['box_edges'])
            assert p['all0']['absolute'] == [float(det['box_edge_error'])]
            assert set(p) == {k+str(d) for k in ('all', 'bg') for d in (0,1,3)}
            for key, item in p.items():
                subset, radius = key[:-1], int(key[-1])
                v = np.array(item['absolute'])
                assert v.shape == (1+2*radius,) and np.isfinite(v).all() and (v >= 0).all()
                assert 0 <= item['n'] == sizes.setdefault(key, item['n'])
                assert item['n'] or not v.any()
                if subset == 'bg':
                    broader = p['all'+str(radius)]
                    assert item['n'] <= broader['n'] and (v <= np.array(broader['absolute']) + 1.e-8).all()
                if radius:
                    prior = p[subset+str(radius//2)]
                    assert item['n'] <= prior['n']
                    diff = radius-radius//2
                    assert (v[diff:-diff] <= np.array(prior['absolute']) + 1.e-8).all()
            measurements.append(r)
    groups = group(measurements)
    rng = np.random.default_rng(20261227)
    draws = rng.integers(0, len(names), size=(5000, len(names)))
    weights = np.array([np.bincount(r, minlength=len(names)) for r in draws], float)
    profiles, summary, samples = [], [], []
    for subset in ('all', 'bg'):
        for radius in (0, 1, 3):
            key = subset+str(radius)
            count = np.array([r['profile'][key]['n'] for r in groups['L']])
            def series(method):
                return np.array([r['profile'][key]['absolute'] for r in groups[method]])
            reference = series('L')
            for method in meta['methods']:
                absolute = series(method)
                delta = absolute - reference
                info = dict(method=method, subset=subset, radius=radius,
                            images=int((count > 0).sum()), crossings=int(count.sum()))
                for i, pos in enumerate(range(-radius, radius+1)):
                    profiles.append(dict(**info, offset=pos, mae=absolute[:, i].sum()/count.sum(),
                                         delta=delta[:, i].sum()/count.sum()))
                if radius and method != 'L':
                    stats = statistics(delta, count, radius, weights)
                    summary.append(dict(**info, **stats))
                    for name, n, row in zip(names, count, delta, strict=True):
                        samples.append(dict(name=name, method=method, subset=subset, radius=radius,
                                            n=n, center_sum=row[radius],
                                            nearest_sum=(row[radius-1]+row[radius+1])/2.,
                                            neighbors_sum=(row.sum()-row[radius])/(2*radius)))
                    print(subset, radius, method, info['crossings'], 'crossing / excess (±1) / excess (all)',
                          *(round(stats[k], 5) for k in ('center', 'excess_nearest', 'excess_neighbors')))
    out.mkdir(exist_ok=True, parents=True)
    write_table(out/'profile.csv', profiles)
    write_table(out/'summary.csv', summary)
    write_table(out/'by_image.csv', samples)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('--table', type=Path, default=RESULTS/'dynamic-1227/test')
    p.add_argument('--out', type=Path, default=RESULTS/'dynamic-1227/seam')
    a = p.parse_args()
    audit(a.raw, a.table, a.out)
