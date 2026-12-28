"""Audit post-hoc conditional rankings and the two fixed trajectory diagnostics."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from dynamic_controls import group, read
from verify_overnight import ROOT, RESULTS, load, sha, write_table, boot_delta


def extract(t, b, r):
    name = t['name']
    assert b['name'] == r['name'] == name
    assert t['base'] == b['sha'] and t['sha'] == r['sha'] and t['reason'] == r['reason']
    assert int(r['edits']) == t['edits'] and int(r['attempted']) == t['attempted']
    moves, prefixes = t['actions'], t['prefixes']
    assert int(r['decisions']) == len(moves) <= 24 and int(r['planned']) == len(prefixes)
    assert [m['step'] for m in moves] == list(range(1, len(moves)+1))
    actions = [m for m in moves if m['choice']]
    assert moves[:len(actions)] == actions and len(moves)-len(actions) in (0, 1)
    assert len(prefixes) == len(actions) == len({m['position'] for m in actions})
    assert t['edits'] <= t['attempted'] <= len(actions)
    base = {k:float(b[k]) for k in ('sse','bg','pred_sse')}
    base.update(step=0, size=int(b['size']), delta_w=0., sha=b['sha'])
    feasible = [base]
    action_rows = []
    bits = 0.
    for a in moves:
        active = bool(a['choice'])
        i = a['step']
        assert 1 <= a['rank'] <= a['valid']+1 <= 145
        assert (a['rank'] == 1) == (a['choice'] == a['freeze'])
        if i == 1:
            assert a['rank'] == 1 and a['choice'] == a['no_error'] == a['no_budget']
        row = dict(name=name, **a, committed=active and i <= t['edits'],
                   attempted=active and i <= t['attempted'])
        if active:
            assert 1 <= a['choice'] <= 144 and abs(a['delta']) == 1
            bits += a['symbol_bits']
            assert abs(bits-a['bit_estimate']) < 1.e-4
            p = prefixes[i-1]
            assert p['step'] == i and p['within'] == (p['size'] <= base['size'])
            assert p['gap'] < 2.e-4 and p['size'] > 0 and len(p['sha']) == len(p['luma_sha']) == 64
            assert min(p['bg'],p['sse']) > 0 and math.isfinite(p['delta_w'])
            if p['guard']:
                assert p['delta_w'] < 0 and p['bg']+p['sse'] <= 1.0101*(base['bg']+base['sse'])
                if p['within']:
                    feasible.append(p)
            row.update(p, measured_bits=8*(p['size']-base['size']),
                       estimate_delta=a['predicted_w']-t['initial_w'],
                       target_gain=10*math.log10(base['sse']/p['sse']))
        action_rows.append(row)
    if t['attempted']:
        p = prefixes[t['attempted']-1]
        assert p['delta_w'] == float(r['guard_delta'])
        assert t['reason'] == ('quality' if not p['guard'] else ('bytes' if not p['within'] else 'accepted'))
        assert int(r['trial_bytes']) == (p['size'] if p['guard'] else 0)
    else:
        assert t['reason'] == 'stop'
    decision = prefixes[t['edits']-1] if t['edits'] else base
    assert decision in feasible
    assert decision['sha'] == r['sha'] and decision['size'] == int(r['size'])
    assert decision['sse'] == float(r['sse']) and decision['bg'] == float(r['bg'])
    picks = dict(L=base, S24=decision, best_predicted=min(feasible, key=lambda p:p['delta_w']),
                 best_annotated=min(feasible, key=lambda p:p['sse']))
    assert picks['best_annotated']['sse'] <= decision['sse']
    result = [dict(name=name, method=k, eligible=len(feasible)-1,
                   **{field:p[field] for field in ('step','size','sha','sse','bg','pred_sse','delta_w')})
              for k,p in picks.items()]
    return action_rows, result


def conditional(actions):
    count = len(actions)
    def changed(key):
        return sum(a[key] != a['choice'] for a in actions)
    return dict(decisions=count, images=len({a['name'] for a in actions}),
                stops=sum(a['choice'] == 0 for a in actions),
                static_changes=changed('freeze'), no_error_changes=changed('no_error'),
                no_budget_changes=changed('no_budget'), rank10=sum(a['rank'] > 10 for a in actions),
                median_rank=np.median([a['rank'] for a in actions]) if count else None,
                initial_stop=sum(a['freeze'] == 0 for a in actions),
                savings=sum(bool(a.get('saving')) for a in actions))


def audit(folder, table, out):
    protocol = load(folder/'protocol.json')
    meta = load(table/'audit.json')
    key = protocol['split']
    assert key in ('test','val') and protocol['method'] == 'S24'
    assert protocol['script'] == sha((ROOT/'experiments/code-editing/ops/trace_dynamic.py').read_bytes())
    assert protocol['rows'] == meta['splits'][key]['files']['rows.json']
    assert protocol['config'] == meta['sha256'] and protocol['names'] == meta['splits'][key]['names']
    rows = group(read(table/'details.csv'))
    n = len(protocol['names'])
    assert n == len(rows['S24']) == len(rows['L']) and (key != 'test' or n == 664)
    actions, choices = [], []
    for i, name in enumerate(protocol['names']):
        t = load(folder/(Path(name).stem+'.json'))
        records, picked = extract(t, rows['L'][i], rows['S24'][i])
        actions.extend(records)
        choices.extend(picked)
    both = [a for a in actions if a['step'] > 1]
    edited = [a for a in both if a['choice']]
    final = [a for a in edited if a['committed']]
    summary = [dict(subset=k, **conditional(s)) for k,s in
               [('all',actions),('later',both),('later_moves',edited),('later_committed',final)]]
    for i in range(1,25):
        summary.append(dict(subset=str(i), **conditional([a for a in actions if a['step'] == i])))
    groups = group(choices)
    def arr(k,c):
        return np.array([r[c] for r in groups[k]])
    paired = []
    sample = np.random.default_rng(20261227).integers(0,n,(5000,n))
    for ref in ('L','S24'):
        for k in ('S24','best_predicted','best_annotated'):
            if k == ref:
                continue
            v, w = arr(ref,'sse'), arr(k,'sse')
            g, lo, hi = boot_delta(v,w,sample)
            bg, blo, bhi = boot_delta(arr(ref,'bg'),arr(k,'bg'),sample)
            size = arr(k,'size')
            assert np.all(size <= arr('L','size'))
            paired.append(dict(reference=ref,method=k,images=n,gain=g,lo=lo,hi=hi,bg=bg,bg_lo=blo,bg_hi=bhi,
                               bytes=size.sum(),edits=arr(k,'step').mean(),better=(w<v).sum(),
                               same=(w==v).sum(),worse=(w>v).sum()))
    prefix = [r for r in actions if r['choice']]
    meta = dict(images=n, decisions=len(actions), prefixes=len(prefix),
                committed=sum(r['committed'] for r in prefix),
                savings=sum(r['committed'] and r['saving'] for r in prefix),
                valid=sum(r['guard'] and r['within'] for r in prefix),
                no_feasible=int((arr('S24','eligible') == 0).sum()),
                byte_failure=sum(not r['within'] for r in prefix),
                quality_failure=sum(not r['guard'] for r in prefix),
                avg_bit_mae=float(np.mean([abs(r['measured_bits']-r['bit_estimate']) for r in prefix])),
                max_decode_diff=max(r['gap'] for r in prefix))
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/'decisions.csv', actions)
    write_table(out/'paths.csv', choices)
    write_table(out/'conditional.csv', summary)
    write_table(out/'alternatives.csv', paired)
    (out/'summary.json').write_text(json.dumps(meta, indent=1, allow_nan=False)+'\n')
    print(meta)
    print(summary[1])
    for r in paired:
        print(r['reference'], r['method'], round(r['gain'],4))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('--table', type=Path, default=RESULTS/'dynamic-1227/test')
    p.add_argument('--out', type=Path, default=RESULTS/'dynamic-1227/mechanism')
    a = p.parse_args()
    audit(a.data, a.table, a.out)
