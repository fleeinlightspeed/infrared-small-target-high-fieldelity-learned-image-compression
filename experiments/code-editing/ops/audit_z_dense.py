"""Independent checks and post hoc error accounting, without training or changing decisions."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from response_policy import ResponseActor


def load(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def check(a, b):
    assert abs(float(a) - float(b)) <= 1.e-6, (a, b)


def getcsv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def table(path, records):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def decomposition(r, truth, j, parent_obj, g, hist, previous):
    key, sign = r['keys'][j].tolist()
    # Columns 19 and 20 store asinh(full change/100) and asinh(ROI change/5).
    # The direct-estimate rule and this energy come from the cached student features.
    full, roi = r['x'][j, [19, 20]].tolist()
    assert max(abs(full), abs(roi)) < 8
    predicted = -float(r['rule'][j])
    obj_hat = -5*math.sinh(roi) - .2*math.sinh(full)
    obj = parent_obj - float(truth[j, 1])
    return dict(coord=key, sign=sign, previous_change=hist[key], last_edit=previous.get(key, 0),
                feature_2=float(r['x'][j, 1]), proxy_gain=predicted, estimated_distortion_gain=obj_hat,
                estimated_rate_term=predicted-obj_hat, measured_distortion_gain=obj,
                measured_context_rate_term=g-obj, measured_gain=g)


@torch.no_grad()
def audit(root, out):
    pilot, aligned, dense = root/'z-pilot/result', root/'z-align', root/'z-dense'
    records = getcsv(dense/'eval/states.csv')
    keys = {(r['name'],int(r['step'])):r for r in records}
    assert len(records) == len(keys) == 351
    log = json.loads((dense/'fit/fit.json').read_text())
    assert log['seed'] == 122843 and log['updates'] == 280 and len(log['history']) == 40
    assert hashlib.sha256((dense/'fit/student.pt').read_bytes()).hexdigest() == log['weights_sha256']
    # Independently check shuffling of the 223 identical states. No optimization here.
    torch.manual_seed(122843)
    actors = {'ce': ResponseActor()}
    batches = hashlib.sha256()
    for _ in range(40):
        batches.update(torch.randperm(223).numpy().tobytes())
    assert batches.hexdigest() == log['batches_sha256']
    actors['dense'] = ResponseActor()
    for tag, folder in [('ce', aligned), ('dense', dense)]:
        actors[tag].load_state_dict(load(folder/'fit/student.pt'))
        actors[tag].eval()

    seen, reverse, selected, details = [], [], [], []
    counts = {'fit':Counter(), 'hold':Counter()}
    for i in range(24):
        name = f'{i:02}.pt'
        saved = load(pilot/'raw'/name)
        fold = saved['fold']
        c = counts[fold]
        if fold == 'fit':
            more = load(aligned/'values'/name)
        history, last = Counter(), {}
        parent_j, parent_obj = 0., 0.
        for t,r in enumerate(saved['rows'], 1):
            check(r['last'], parent_j)
            key = saved['name'], t
            if fold == 'hold' or t-1 in more['rows']:
                seen.append(key)
                row = keys[key]
                assert row['fold'] == fold
                truth = r['truth'] if fold == 'hold' else more['rows'][t-1]
                assert len(truth) == 144 and r['valid'].all()
                rate = truth[:, 2]
                raw = truth[:, 1] + .075*rate + .30*(rate+2).relu() + 1.8*(rate-8).relu()
                torch.testing.assert_close(raw, truth[:, 0], rtol=1.e-6, atol=1.e-6)
                g = torch.cat([torch.zeros(1, dtype=torch.double), parent_j-truth[:, 0].double()])
                assert int(g.argmax()) == int(row['target'])
                check(g.max(), row['oracle'])
                c['states'] += 1
                c['candidates'] += len(truth)
                c['beneficial'] += int((g[1:] > 1.e-4).sum())
                undo = torch.tensor([history[addr]*direction < 0 for addr,direction in r['keys'].tolist()])
                c['feature_indicator_disagreements'] += int((undo != (r['x'][:, 1] > 1.)).sum())
                c['reverse'] += int(undo.sum())
                c['reverse_positive'] += int((undo & (g[1:] > 1.e-4)).sum())
                c['reverse_harm'] += int((undo & (g[1:] < -1.e-4)).sum())
                if fold == 'hold':
                    for j in undo.nonzero().flatten().tolist():
                        reverse.append(dict(name=key[0], step=t, choice=j+1,
                            **decomposition(r, truth, j, parent_obj, float(g[j+1]), history, last)))
                for tag, actor in actors.items():
                    scores = actor(r['x'][None], r['valid'][None])[0]
                    a = int(scores.argmax())
                    assert int(row[tag+'_choice']) == a
                    check(row[tag+'_gain'], g[a])
                    check(row[tag+'_regret'], g.max()-g[a])
                    assert int(row[tag+'_opt']) == int(g[a] >= g.max()-1.e-6)
                    top5 = torch.argsort(scores, descending=True, stable=True)[:5]
                    assert int(row[tag+'_opt5']) == int(g[top5].max() >= g.max()-1.e-6)
                    bad_undo = a > 0 and bool(undo[a-1]) and g[a].item() < -1.e-4
                    assert int(row[tag+'_bad_undo']) == int(bad_undo)
                    assert int(row[tag+'_harm']) == int(g[a] < -1.e-4)
                    assert int(row[tag+'_noop']) == int(a == 0)
                    above = scores[1:] > scores[0]
                    true = g[1:] > 1.e-4
                    for metric, test in [('tp', above & true), ('tn', ~above & ~true),
                                         ('fp', above & ~true), ('fn', ~above & true)]:
                        assert int(row[tag+'_'+metric]) == int(test.sum())
                    c[tag+'_reverse_above_noop'] += int((above & undo).sum())
                    c[tag+'_reverse_chosen'] += int(a > 0 and undo[a-1])
                    if fold == 'hold' and a:
                        selected.append(dict(name=key[0], step=t, model=tag, choice=a, bad_undo=int(bad_undo),
                            **decomposition(r, truth, a-1, parent_obj, float(g[a]), history, last)))
                check(row['delta'], float(row['dense_gain']) - float(row['ce_gain']))
                if fold == 'hold' and row['ce_choice'] != row['dense_choice']:
                    details.append({k:row[k] for k in ['name','step','ce_choice','dense_choice','ce_gain',
                         'dense_gain','delta','ce_bad_undo','dense_bad_undo','oracle']})
            if r['choice'] >= 0:
                addr,direction = r['zkeys'][r['choice']].tolist()
                history[addr] += direction
                last[addr] = t
                parent_j, parent_obj, _ = r['zval'][r['choice']].tolist()
    assert seen == list(keys)
    assert counts['fit']['states'] == 223 and counts['hold']['states'] == 128
    assert counts['fit']['beneficial'] == 7843
    doc = json.loads((dense/'eval/summary.json').read_text())
    report = dict(counts=counts, shuffle_order_verified=True, paired={}, losses={})
    for stage, lo, hi in [('all',1,16), ('1-4',1,4), ('5-8',5,8), ('9-16',9,16)]:
        current = [r for r in records if r['fold']=='hold' and lo <= int(r['step']) <= hi]
        points = [r for r in selected if lo <= r['step'] <= hi]
        obs = doc['hold'][stage]
        report['losses'][stage] = {}
        for tag in actors:
            loss = [r for r in points if r['model']==tag and r['measured_gain'] < -1.e-4]
            undo = [r for r in loss if r['bad_undo']]
            assert len(loss) == obs[tag+'_harm'] and len(undo) == obs[tag+'_bad_undo']
            total_loss = -sum(r['measured_gain'] for r in loss)
            undo_loss = -sum(r['measured_gain'] for r in undo)
            check(total_loss, -obs[tag+'_negative_sum'])
            check(sum(float(r[tag+'_gain']) for r in current)/len(current), obs[tag+'_gain'])
            def average_error(prediction, target):
                return sum(abs(r[prediction] - r[target]) for r in undo)/len(undo)
            report['losses'][stage][tag] = dict(harm=len(loss), total_loss=total_loss, undo=len(undo),
                undo_loss=undo_loss, undo_loss_share=undo_loss/total_loss, mean_loss=total_loss/len(loss),
                other_loss=total_loss-undo_loss,
                distortion_sign_errors=sum(r['estimated_distortion_gain']>0>r['measured_distortion_gain'] for r in undo),
                distortion_mae_on_undo=average_error('estimated_distortion_gain','measured_distortion_gain'),
                rate_term_mae_on_undo=average_error('estimated_rate_term','measured_context_rate_term'),
                distinct_undo_keys=len({(r['name'],r['coord']) for r in undo}),
                proxy_positive_on_undo=sum(r['proxy_gain']>0 for r in undo))
        delta = np.reshape([float(r['delta']) for r in current], (8, hi-lo+1)).mean(axis=1)
        check(delta.mean(), obs['delta'])
        sample = np.random.default_rng(122843).choice(delta, size=(5000,8), replace=True)
        ci = np.percentile(sample.mean(axis=1), [2.5,97.5])
        np.testing.assert_allclose(ci, doc['paired'][stage]['delta']['ci95'], atol=1.e-8)
        report['paired'][stage] = dict(delta=delta.tolist(), ci95=ci.tolist())
    details.sort(key=lambda r:float(r['delta']))
    report['changes'] = dict(changed=len(details),
        improved=sum(float(r['delta'])>1.e-4 for r in details),
        worse=sum(float(r['delta'])< -1.e-4 for r in details),
        positive_delta=sum(max(0,float(r['delta'])) for r in details),
        negative_delta=sum(min(0,float(r['delta'])) for r in details),
        worst_two_delta=sum(float(r['delta']) for r in details[:2]))
    out.mkdir(exist_ok=False)
    table(out/'changed.csv', details)
    table(out/'reverse.csv', reverse)
    table(out/'selected.csv', selected)
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('out', type=Path)
    torch.set_num_threads(2)
    args = parser.parse_args()
    audit(args.results, args.out)
