"""Recheck the speed measurements against packet digests and frozen sources.

Each category has a different timing boundary. Do not pool measurements across
the rotating development benchmark, the independent fresh-process PNG test and
the complete fixed-input batch run. The first two comparisons are paired by name.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from dynamic_controls import read, group
from verify_overnight import RESULTS, ROOT, load, sha, write_table, check_sources

OPS = ROOT/'experiments/code-editing/ops'
PACKAGE = '937ca0bb6af331f54f430ae216c4048debbad48ba48558f7ef39f7d9a07e9b7f'


def describe(ms):
    col = np.asarray(ms, dtype=float)
    assert col.ndim == 1 and np.isfinite(col).all() and col.min() > 0
    return dict(mean=col.mean(), median=np.median(col), p95=np.percentile(col, 95))


def relative(before, after):
    # Units are elapsed ms. Speedup is the ratio of total elapsed times.
    before, after = [np.asarray(col, float) for col in (before, after)]
    assert before.shape == after.shape
    positions = np.random.default_rng(20261227).integers(len(after), size=(5000, len(after)))
    sample = before[positions].mean(1)/after[positions].mean(1)
    lo, hi = np.percentile(sample, [2.5, 97.5])
    return dict(speedup=before.mean()/after.mean(), lo=lo, hi=hi,
                delta_ms=(after-before).mean(), faster=int(np.sum(before > after)))


def contrasted(base, after, ref, method, field, scale, **extra):
    names = [q['name'] for q in base]
    assert len(names)==len(set(names)) and names==[q['name'] for q in after]
    a,b = [np.array([float(r[field])*scale for r in group]) for group in (base,after)]
    assert all(v.ndim==1 and np.isfinite(v).all() and (v>0).all() for v in (a,b))
    return dict(reference=ref, method=method, images=len(names), **extra,
                reference_ms=a.mean(), method_ms=b.mean(), **relative(a,b))


def test_pairs(root,out):
    measures = group(read(root/'test/details.csv'))
    pairs = [('C16','Plain16'),('Teacher24','S24'),('Teacher4','R4'),
             ('C16','S16'),('C16','S24'),('C32','S32'),('C32','R2'),('C32','R4'),
             ('L','S24'),('L','R2'),('L','R4')]
    reports = [contrasted(measures[a],measures[b],a,b,'seconds',1000) for a,b in pairs]
    assert all(v['images']==664 for v in reports)
    write_table(out/'test_pairs.csv',reports)


def benchmark(path, root, out):
    meta, rows = load(path/'summary.json'), load(path/'rows.json')
    frozen = load(root/'rotation.json')
    assert frozen == meta['config']
    reference = {r['name']: r for r in load(root/'frozen.json')}
    assert all(r == reference[r['name']] for r in frozen)
    check_sources(meta['files'])
    split = load(RESULTS/'seq32/split.json')
    names = meta['names']
    assert names == split['val']+split['train'][583:] and len(names) == 80
    assert meta['warm'] == split['train'][:3]
    rules = {r['name']: ['original', 'reuse'] +
             (['graph', 'both'] if r['config']['mode'] == 'dynamic' else []) for r in frozen}
    stage = {k for k in rules if 'both' in rules[k]}
    assert set(meta['capture']) == stage
    assert all(m['graphs'] >= 1 and m['seconds'] > 0 for m in meta['capture'].values())
    assert len(rows) == len(names)*sum(map(len, rules.values()))
    values, originals = defaultdict(list), {}
    for r in rows:
        key = r['name'], r['method']
        assert r['path'] in rules[key[1]]
        fields = tuple(r[k] for k in ('sha','base_sha','bytes','calls','reason','reconstructions'))
        assert fields == originals.setdefault(key, fields)
        values[key[1], r['path']].append(r)
    assert len(originals) == len(rules)*len(names)
    for n in names:
        assert len({originals[n, k][1] for k in rules}) == 1
    stats = []
    for (k, label), sample in values.items():
        assert [r['name'] for r in sample] == names
        ms = [r['ms'] for r in sample]
        baseline = [r['ms'] for r in values[k, 'original']]
        s = describe(ms)
        for field, value in s.items():
            np.testing.assert_allclose(value, meta['summary'][k+'_'+label][field], atol=1.e-7)
        rec = dict(method=k, path=label, images=len(ms), **s, **relative(baseline, ms))
        if label in ('graph', 'both'):
            rec.update(graph_setup_ms=1000*meta['capture'][k]['seconds'],
                       graphs=meta['capture'][k]['graphs'])
        stats.append(rec)
    write_table(out/'rotation.csv', sorted(stats, key=lambda r: (r['method'],r['path'])))
    write_table(out/'rotation_rows.csv', rows)
    pairs = []
    for a,b in [('Teacher24','S24'),('C16','S24'),('C32','R2'),('C32','R4')]:
        for left,right in [('original','original'),('reuse','reuse'),('reuse','both')]:
            pairs.append(contrasted(values[a,left],values[b,right],a,b,'ms',1.,
                                    reference_path=left,method_path=right))
    write_table(out/'rotation_pairs.csv',pairs)
    print('Rotation', len(values), 'conditions with parity on', len(names), 'images')


def verify_environment(row, source, digest):
    assert row['release'] == PACKAGE and row['reference'] == digest
    assert row['script'] == sha((OPS/source).read_bytes())


def memory(path, root, out):
    expected = group(read(root/'test/details.csv'))
    audit = load(root/'test/audit.json')
    names = audit['splits']['test']['names']
    assert len(names) == 664
    subset, first = names[::8], names[1]
    profiles, rows, pids = [], [], set()
    base = {}
    for k in ('L','S24','R2','R4'):
        for tag in (['default'] if k == 'L' else ['default','fast']):
            run = load(path/(k+'_'+tag+'.json'))
            verify_environment(run, 'profile_dynamic.py', audit['sha256'])
            assert run['pid'] not in pids and run['fast'] == (tag == 'fast') and run['method'] == k
            pids.add(run['pid'])
            data = run['records']
            assert [r['name'] for r in data] == subset and run['warmup']['name'] == first
            lookup = {r['name']: r['sha'] for r in expected[k]}
            for r in [run['warmup']] + data:
                assert r['method'] == k and lookup[r['name']] == r['sha']
                assert r['full_allocated'] >= r['encode_allocated'] > 0
                assert r['full_reserved'] >= r['encode_reserved'] > 0
                np.testing.assert_allclose(r['total_ms'], r['read_ms']+r['predict_ms']+r['encode_ms'])
            rows.extend(dict(path=tag, **r) for r in data)
            total = [r['total_ms'] for r in data]
            rec = dict(method=k, path=tag, images=len(data), **describe(total),
                       steady_mib=run['steady']/2**20, first_ms=run['warmup']['total_ms'])
            for field in ('read_ms','predict_ms','encode_ms','check_ms'):
                rec[field] = np.mean([r[field] for r in data])
            for field in ('encode_allocated','encode_reserved','full_allocated','full_reserved'):
                rec[field+'_mib'] = max(r[field] for r in data)/2**20
            if tag == 'default':
                base[k] = total
            rec.update(relative(base[k], total))
            profiles.append(rec)
            print('PNG', k, tag, round(rec['mean'], 1), 'ms', round(rec['encode_allocated_mib'], 1), 'MiB')
    assert len(pids) == 7
    write_table(out/'profile.csv', profiles)
    write_table(out/'profile_rows.csv', rows)


def live(path, table):
    run = load(path/'summary.json')
    source = load(table/'audit.json')
    verify_environment(run, 'check_dynamic_release.py', source['sha256'])
    assert run['reuse'] and run['graph'] and run['dy'] == source['quantization']
    assert run['names'] == source['splits'][run['split']]['names'][:len(run['names'])]
    expected = group(read(table/'details.csv'))
    data = group(read(path/'timings.csv'))
    assert set(data) == set(run['methods'])
    for k, rows in data.items():
        assert [r['name'] for r in rows] == run['names']
        for r, record in zip(rows, expected[k]):
            assert (r['name'], r['size'], r['sha'], r['luma'], r['edits'], r['pixels']) == (
                record['name'], record['size'], record['sha'], record['luma_sha'],
                record['edits'], record['predicted'])
            np.testing.assert_allclose(float(r['total_ms']), sum(float(r[f]) for f in
                                       ('read_ms', 'predict_ms', 'encode_ms')))
        print('Deployment', table.name, k, len(rows), 'exact matches')
        yield dict(run=table.name, method=k, images=len(rows), dy=run['dy'],
                   **describe([r['total_ms'] for r in rows]))


def run(a):
    out = a.out or a.root/'timing'
    out.mkdir(exist_ok=True, parents=True)
    test_pairs(a.root,out)
    if a.benchmark:
        benchmark(a.benchmark, a.root, out)
    if a.memory:
        memory(a.memory, a.root, out)
    if a.live:
        all_live = [row for run, table in a.live for row in live(Path(run), a.root/table)]
        write_table(out/'deploy.csv', all_live)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=RESULTS/'dynamic-1227')
    p.add_argument('--out', type=Path)
    p.add_argument('--benchmark', type=Path)
    p.add_argument('--memory', type=Path)
    p.add_argument('--live', nargs=2, action='append', metavar=('PATH','TABLE'))
    run(p.parse_args())
