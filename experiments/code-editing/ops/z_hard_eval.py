"""Paired replay. Read frozen weights only. The best edit is from the same logits."""
import argparse
import json
from pathlib import Path

import numpy as np

import z_hard_fit as hard
import z_dense_eval as prior
import z_align_eval as align
import z_pilot_eval as pilot

TAGS = ('ce', 'dense', 'hard')
EPS = align.EPS


def records_for(root, baseline_only=False):
    _, train, meta = hard.preparation(root)
    align_dir, dense_dir, new = root/'z-align', root/'z-dense', root/'z-hard/fit'
    assert align.digest(dense_dir/'fit/student.pt') == '9eca2e43d1ebdb26af8b5dbcef6a21fab4ba4681d0e4a6d7817ce0f53488d6dc'
    assert align.digest(dense_dir/'eval/states.csv') == '2f12811f8bf517277f4e7f41bb619aa4f6a74b206849d0189d6bee971ca64c67'
    actors = {'ce': align.network(align_dir/'fit/student.pt'),
              'dense': align.network(dense_dir/'fit/student.pt')}
    if not baseline_only:
        before = json.loads((new/'run.json').read_text())
        for key in ('inputs_sha256', 'code_sha256', 'batches_sha256', 'protocol_sha256', 'seed'):
            assert before[key] == meta[key]
        log = json.loads((new/'fit.json').read_text())
        assert log['weights_sha256'] == align.digest(new/'student.pt')
        assert log['updates'] == 280 and log['batches_sha256'] == meta['batches_sha256']
        actors['hard'] = align.network(new/'student.pt')
    _, hold = align.data_for(root/'z-pilot/result', align_dir/'values', False)
    past = {(r['name'],int(r['step'])):r for r in prior.read_rows(align_dir/'fit/states.csv')}
    refs = train + hold
    rows = prior.evaluate(refs, actors, past)
    frozen = prior.read_rows(dense_dir/'eval/states.csv')
    assert len(rows) == len(frozen) == 351
    for r, old, ref in zip(rows, frozen, refs):
        for k,v in old.items():
            assert str(r[k]) == v, (k, r[k], v)
        # The prior evaluation's delta was dense minus CE.
        r['dense_delta'] = r.pop('delta')
        _, _, _, state, hist, _, _, _ = ref
        for tag in actors:
            def get(key):
                return r[tag+'_'+key]
            move = get('edit_choice')
            coord, sign = state['keys'][move-1].tolist()
            g = get('edit_gain')
            reverse = hist.get(coord,0)*sign < 0
            r[tag+'_undo_loss'] = -get('gain') if get('bad_undo') else 0.
            r[tag+'_edit_harm'] = int(g < -EPS)
            r[tag+'_edit_bad_undo'] = int(reverse and g < -EPS)
            r[tag+'_edit_undo_loss'] = -g if reverse and g < -EPS else 0.
            r[tag+'_skip_avoided_loss'] = -g if get('skip_avoided_harm') else 0.
            r[tag+'_skip_missed_value'] = g if get('skip_missed_gain') else 0.
            r[tag+'_gate'] = get('gain') - g
            assert abs(get('gate') - get('skip_avoided_loss') + get('skip_missed_value')) < 1.e-6
        if not baseline_only:
            r['delta'] = r['hard_gain'] - r['ce_gain']
            r['edit_delta'] = r['hard_edit_gain'] - r['ce_edit_gain']
            r['gate_delta'] = r['hard_gate'] - r['ce_gate']
            assert abs(r['delta'] - r['edit_delta'] - r['gate_delta']) < 1.e-6
    return rows


def aggregate(rs):
    n = len(rs)
    def mean(key):
        return float(np.mean([r[key] for r in rs]))
    out = dict(n=n, oracle=mean('oracle'), z24_gain=mean('z24_gain'), delta=mean('delta'),
               edit_delta=mean('edit_delta'), gate_delta=mean('gate_delta'),
               wins=sum(r['delta']>EPS for r in rs), worse=sum(r['delta'] < -EPS for r in rs),
               same_edit=sum(r['hard_edit_choice']==r['ce_edit_choice'] for r in rs),
               same_choice=sum(r['hard_choice']==r['ce_choice'] for r in rs))
    for tag in TAGS:
        a = {k:sum(r[tag+'_'+k] for r in rs) for k in (
            *prior.COUNTS,'edit_bad_undo','edit_harm','undo_loss','edit_undo_loss',
            'skip_avoided_loss','skip_missed_value')}
        a.update({k:mean(tag+'_'+k) for k in ('gain','edit_gain','gate','rho','pair','regret')})
        values = np.array([r[tag+'_gain'] for r in rs])
        a.update(median=float(np.median(values)), positive_sum=float(values[values>EPS].sum()),
                 negative_sum=float(values[values < -EPS].sum()), edits=n-a['noop'],
                 harm_rate=a['harm']/n, harm_when_editing=prior.ratio(a['harm'],n-a['noop']),
                 undo_loss_per_state=a['undo_loss']/n)
        assert a['edits'] == a['harm'] + a['positive']
        assert a['noop'] == a['skip_avoided_harm'] + a['skip_missed_gain']
        assert a['edit_harm'] == a['harm'] + a['skip_avoided_harm']
        out.update({tag+'_'+k:v for k,v in a.items()})
    return out


def uncertainty(images):
    assert len(images) == 8 and len({i['n'] for i in images}) == 1
    draws = np.random.default_rng(pilot.SEED).integers(8, size=(5000,8))
    result = {}
    for metric in ('delta','edit_delta','gate_delta','hard_gain','hard_edit_gain','hard_gate',
                   'harm_rate','undo_loss_per_state','rho','pair','noop','bad_undo','opt'):
        def per_image(r):
            if metric in r:
                return r[metric]
            gap = r['hard_'+metric] - r['ce_'+metric]
            return gap/r['n'] if metric in ('noop','bad_undo','opt') else gap
        a = np.array([per_image(im) for im in images])
        loo = (a.sum()-a)/7
        result[metric] = dict(mean=float(a.mean()), median=float(np.median(a)),
            positive=int((a>0).sum()),negative=int((a<0).sum()),
            ci95=np.quantile(a[draws].mean(axis=1),[.025,.975]).tolist(),
            remove_one=[float(loo.min()),float(loo.max())])
    return result


def summarize(rows):
    fit = [r for r in rows if r['fold']=='fit']
    held = [r for r in rows if r['fold']=='hold']
    assert len(fit)==223 and len(held)==128
    assert not {r['name'] for r in held} & {r['name'] for r in fit}
    out = dict(fit=aggregate(fit),hold={},paired={})
    per_image = []
    for stage,(lo,hi) in prior.STAGES.items():
        group = [r for r in held if lo <= r['step'] <= hi]
        images = [dict(name=name,stage=stage,**aggregate([r for r in group if r['name']==name]))
                  for name in dict.fromkeys(r['name'] for r in held)]
        out['hold'][stage] = aggregate(group)
        out['paired'][stage] = uncertainty(images)
        per_image.extend(images)
    return out, per_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--out', type=Path)
    target.add_argument('--check-baselines', action='store_true')
    args = parser.parse_args()
    rows = records_for(args.results, args.check_baselines)
    print('PASS 351 identical CE and dense record pairs')
    if args.check_baselines:
        return
    doc, images = summarize(rows)
    args.out.mkdir(exist_ok=False)
    pilot.write_table(args.out/'states.csv', rows)
    pilot.write_table(args.out/'images.csv', images)
    prior.dump(args.out/'summary.json', doc)
    for stage, record in doc['hold'].items():
        print(stage,{k:record[k] for k in ('ce_gain','hard_gain','delta','edit_delta','gate_delta',
            'ce_harm','hard_harm','hard_noop','ce_bad_undo','hard_bad_undo','ce_undo_loss',
            'hard_undo_loss')}, doc['paired'][stage]['delta'])


if __name__ == '__main__':
    main()
