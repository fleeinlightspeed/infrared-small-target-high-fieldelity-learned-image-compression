"""Frozen, paired evaluation on identical Z states. Never runs an optimizer."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import z_align_eval as align
import z_pilot_eval as pilot
from z_dense_fit import inputs_hash, setup, verified_data

EPS = align.EPS
TAGS = ('ce', 'dense')
COUNTS = ('positive', 'harm', 'noop', 'bad_undo', 'opt', 'opt5',
          'tp', 'fp', 'fn', 'tn', 'skip_avoided_harm', 'skip_missed_gain')
MEANS = ('gain', 'regret', 'rho', 'pair', 'edit_gain', 'margin_mae')
STAGES = {'all': (1, 16), '1-4': (1, 4), '5-8': (5, 8), '9-16': (9, 16)}


def read_rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def prediction(logits, gains, keys, history):
    order = np.argsort(-logits, kind='stable')
    a = int(order[0])
    selected = float(gains[a])
    edit = int(logits[1:].argmax()) + 1
    best = float(gains.max())
    key, sign = keys[a - 1].tolist() if a else (-1, 0)
    undo = history.get(key, 0) * sign < 0
    margins = logits[1:] - logits[0]
    target = gains[1:]
    assert abs(target).min() > EPS
    predicted = margins > 0
    good = target > EPS
    i, j = np.triu_indices(len(target), 1)
    diff = target[i] - target[j]
    ranks = (logits[1:][i] - logits[1:][j]) * diff
    return dict(choice=a, coord=key, sign=sign, gain=selected, regret=best-selected,
                opt=int(selected >= best-1.e-6), opt5=int(gains[order[:5]].max() >= best-1.e-6),
                positive=int(selected > EPS), harm=int(selected < -EPS), noop=int(a == 0),
                bad_undo=int(undo and selected < -EPS),
                rho=pilot.spearman(logits[1:], target),
                pair=float(np.mean(.5 + .5*np.sign(ranks[np.abs(diff) > EPS]))),
                edit_choice=edit, edit_gain=float(gains[edit]), best_margin=float(margins.max()),
                skip_avoided_harm=int(a == 0 and gains[edit] < -EPS),
                skip_missed_gain=int(a == 0 and gains[edit] > EPS),
                tp=int((predicted & good).sum()), fp=int((predicted & ~good).sum()),
                fn=int((~predicted & good).sum()), tn=int((~predicted & ~good).sum()),
                margin_mae=float(np.abs(margins - np.arcsinh(target)).mean()))


@torch.no_grad()
def evaluate(refs, actors, past):
    rows = []
    for name, fold, t, r, history, truth, _, y in refs:
        prev = past[name, t+1]
        assert r['valid'].all() and len(r['keys']) == 144
        gains = np.r_[0., r['last'] - truth[:, 0].double().numpy()]
        assert int(gains.argmax()) == y == int(prev['aligned_target'])
        assert gains[y] > EPS and abs(gains[y] - float(prev['oracle'])) < 1.e-6
        row = dict(name=name, fold=fold, step=t+1, target=y, oracle=float(gains[y]),
                   z24_gain=float(prev['old_z_gain']))
        for tag, actor in actors.items():
            logits = actor(r['x'][None], r['valid'][None])[0].double().numpy()
            assert np.isfinite(logits).all()
            stats = prediction(logits, gains, r['keys'], history)
            if tag == 'ce':
                for k in ('choice', 'coord', 'sign', 'gain', 'regret', 'opt', 'opt5',
                          'positive', 'harm', 'noop', 'bad_undo', 'rho', 'pair'):
                    assert abs(stats[k] - float(prev['new_'+k])) < 1e-7, (name, t, k)
            row.update({tag+'_'+k: v for k, v in stats.items()})
        if 'dense' in actors:
            row['delta'] = row['dense_gain'] - row['ce_gain']
        rows.append(row)
    return rows


def ratio(num, den):
    return num / den if den else None


def summarize(rows):
    n = len(rows)
    s = dict(n=n, oracle=float(np.mean([r['oracle'] for r in rows])),
             z24_gain=float(np.mean([r['z24_gain'] for r in rows])),
             wins=sum(r['delta'] > EPS for r in rows), losses=sum(r['delta'] < -EPS for r in rows),
             same_choice=sum(r['dense_choice'] == r['ce_choice'] for r in rows),
             delta=float(np.mean([r['delta'] for r in rows])))
    for tag in TAGS:
        a = {k: sum(r[tag+'_'+k] for r in rows) for k in COUNTS}
        a.update({k: float(np.mean([r[tag+'_'+k] for r in rows])) for k in MEANS})
        values = np.array([r[tag+'_gain'] for r in rows])
        a.update(median=float(np.median(values)), positive_sum=float(values[values > EPS].sum()),
                 negative_sum=float(values[values < -EPS].sum()), harm_rate=a['harm']/n,
                 edit_harm_rate=ratio(a['harm'], n-a['noop']), precision=ratio(a['tp'], a['tp']+a['fp']),
                 recall=ratio(a['tp'], a['tp']+a['fn']), specificity=ratio(a['tn'], a['tn']+a['fp']))
        assert a['positive'] + a['harm'] + a['noop'] == n
        assert sum(a[k] for k in ('tp', 'fp', 'fn', 'tn')) == 144*n
        s.update({tag+'_'+k:v for k,v in a.items()})
    return s


def paired(images):
    assert len(images) == 8 and len({r['name'] for r in images}) == 8
    assert len({r['n'] for r in images}) == 1
    indices = np.random.default_rng(pilot.SEED).integers(8, size=(5000, 8))
    result = {}
    for metric in ('delta', 'dense_gain', 'ce_gain', 'harm_rate', 'bad_undo', 'opt', 'opt5',
                   'rho', 'pair', 'edit_gain'):
        def val(r):
            if metric in r:
                return r[metric]
            diff = r['dense_'+metric] - r['ce_'+metric]
            return diff / r['n'] if metric in COUNTS else diff
        v = np.array([val(r) for r in images])
        loo = (v.sum() - v) / 7
        result[metric] = dict(mean=float(v.mean()), median=float(np.median(v)),
                              positive=int((v > 0).sum()), negative=int((v < 0).sum()),
                              ci95=np.quantile(v[indices].mean(axis=1), [.025, .975]).tolist(),
                              remove_one=[float(loo.min()), float(loo.max())])
    return result


def aggregate(rows):
    train = [r for r in rows if r['fold'] == 'fit']
    hold = [r for r in rows if r['fold'] == 'hold']
    assert len(train) == 223 and len(hold) == 128
    assert not {r['name'] for r in train} & {r['name'] for r in hold}
    result = dict(fit=summarize(train), hold={}, paired={})
    per_image = []
    for stage, (lo, hi) in STAGES.items():
        group = [r for r in hold if lo <= r['step'] <= hi]
        images = [dict(name=name, stage=stage, **summarize([r for r in group if r['name'] == name]))
                  for name in dict.fromkeys(r['name'] for r in group)]
        result['hold'][stage] = summarize(group)
        result['paired'][stage] = paired(images)
        per_image.extend(images)
    return result, per_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--check-baseline', action='store_true')
    destination.add_argument('--out', type=Path)
    args = parser.parse_args()
    setup()
    root = args.results
    aligned = root / 'z-align'
    frozen = root / 'z-dense/fit'
    tensors, train = verified_data(root)
    actors = {'ce': align.network(aligned / 'fit/student.pt')}
    if not args.check_baseline:
        run = json.loads((frozen / 'run.json').read_text())
        log = json.loads((frozen / 'fit.json').read_text())
        assert log['weights_sha256'] == align.digest(frozen / 'student.pt')
        assert run['protocol_sha256'] == align.digest(frozen.parent / 'PROTOCOL.md')
        assert run['inputs_sha256'] == inputs_hash(tensors)
        for name, sha in run['code_sha256'].items():
            assert align.digest(Path(__file__).with_name(name)) == sha
        actors['dense'] = align.network(frozen / 'student.pt')
    _, hold = align.data_for(root / 'z-pilot/result', aligned / 'values', False)
    past = {(r['name'], int(r['step'])): r for r in read_rows(aligned / 'fit/states.csv')}
    assert len(past) == 351
    records = evaluate(train + hold, actors, past)
    assert len(records) == 351
    print('PASS 351 saved CE decisions, rewards, regrets, top-k, sign, undo and ranking statistics')
    if args.check_baseline:
        return
    doc, images = aggregate(records)
    args.out.mkdir(exist_ok=False)
    pilot.write_table(args.out / 'states.csv', records)
    pilot.write_table(args.out / 'images.csv', images)
    dump(args.out / 'summary.json', doc)
    for stage, s in doc['hold'].items():
        print(stage, {k:s[k] for k in ('n', 'ce_gain', 'dense_gain', 'delta', 'ce_harm',
              'dense_harm', 'dense_noop', 'ce_bad_undo', 'dense_bad_undo')}, doc['paired'][stage]['delta'])


if __name__ == '__main__':
    main()
