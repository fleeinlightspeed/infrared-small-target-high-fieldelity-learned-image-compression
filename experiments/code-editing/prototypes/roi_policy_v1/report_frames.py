"""Recompute paired development metrics from audited raw and transmitted packets."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from labels import digest


def difference(base, trial, index):
    """10 log10 ratio of pooled SSE, resampling complete images in pairs."""
    b = np.asarray(base, dtype=np.float64)
    t = np.asarray(trial, dtype=np.float64)
    assert t.shape == b.shape and (b >= 0).all() and (t >= 0).all()
    ub, ut = b[index].sum(1), t[index].sum(1)
    valid = (ub > 0) & (ut > 0)
    low, high = np.quantile(10*np.log10(ub[valid]/ut[valid]), [.025, .975])
    return dict(gain=10*math.log10(b.sum()/t.sum()), low=float(low), high=float(high),
                valid=int(valid.sum()), better=int((t < b).sum()), worse=int((t > b).sum()),
                same=int((t == b).sum()))


def summarize(rows, seed=1729, samples=10000):
    sets = defaultdict(dict)
    for r in rows:
        key, name = r['method'], r['name']
        assert name not in sets[key]
        sets[key][name] = r
    names = list(sets['L'])
    n = len(names)
    assert n > 0 and all(list(data) == names for data in sets.values())
    index = np.random.default_rng(seed).integers(0, n, (samples, n))
    ref = [sets['L'][name]['sent'] for name in names]
    sse = [r['sse'] for r in ref]
    bg = [r['bg'] for r in ref]
    num = sum(r['target'] for r in ref)
    base_length = sum(r['size'] for r in ref)
    result = {}
    for key, records in sets.items():
        group = list(records.values())
        stats = dict(images=n, fallbacks=sum(r['fallback'] for r in group),
                     stopped=sum(not r['moves'] for r in group),
                     counts={k:sum(r['count'][k] for r in group) for k in group[0]['count']})
        for i, r in enumerate(group):
            sent, trial = r['sent'], r['raw']
            assert (trial['size'] > ref[i]['size']) == r['fallback']
            assert len(r['moves']) == trial['edits'] <= 32
            assert (ref[i] if r['fallback'] else trial) == sent
            assert sent['size'] <= ref[i]['size'] and ref[i]['target'] == trial['target']
        for stage in ('raw', 'sent'):
            data = [r[stage] for r in group]
            ds = [r['sse'] for r in data]
            total = sum(r['size'] for r in data)
            measure = difference(sse, ds, index)
            measure.update(target=10*math.log10(255**2*num/sum(ds)),
                           bg_delta=10*math.log10(sum(bg)/sum(r['bg'] for r in data)),
                           bytes=total, byte_delta=total-base_length, bpp=8*total/(n*65536),
                           changes=sum(r['edits'] > 0 for r in data),
                           edits=sum(r['edits'] for r in data))
            stats[stage] = measure
        if '_' in key:
            budget = int(key.rsplit('_', 1)[-1])
            assert all(len(r['moves']) <= budget for r in group)
            rule = 'Round_' + str(budget)
            if rule in sets and not key.startswith('Round_'):
                stats['vs_round'] = difference([r['sent']['sse'] for r in sets[rule].values()],
                                               [r['sent']['sse'] for r in group], index)
        result[key] = stats
    return dict(seed=seed, samples=samples, images=n, target_pixels=num, methods=result)


def run(a):
    rows = json.loads(a.input.read_text())
    summary = summarize(rows)
    summary['sha256'] = digest(a.input)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'paired.json').write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
    with (a.out / 'table.csv').open('w', newline='') as out:
        writer = None
        for name, v in summary['methods'].items():
            for stage in ('sent', 'raw'):
                data = dict(method=name, stage=stage, images=v['images'], fallback=v['fallbacks'],
                            no_moves=v['stopped'], **v[stage])
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(data))
                    writer.writeheader()
                writer.writerow(data)
            z = v['sent']
            print(f"{name:16s} {z['gain']:+.4f} [{z['low']:+.4f}, {z['high']:+.4f}] "
                  f"{z['byte_delta']:+d}B  changed {z['changes']}, fallback {v['fallbacks']}, "
                  f"raw {v['raw']['gain']:+.4f} dB, {v['raw']['byte_delta']:+d}B")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    run(p.parse_args())
