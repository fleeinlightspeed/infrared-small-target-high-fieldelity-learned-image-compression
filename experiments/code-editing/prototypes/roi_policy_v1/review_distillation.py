"""Standalone checks for the full teacher labels and all three student runs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from labels import digest, groups, read_dev
from report_frames import difference, summarize


def read(p):
    return json.loads(p.read_text())


def check_numeric(a, b):
    # CPython 3.12 changed float summation. Require exact discrete fields and
    # bound cross-runtime rounding of dB by 1e-12, with no relative tolerance.
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            check_numeric(v, b[k])
    elif isinstance(a, float):
        assert isinstance(b, float) and math.isclose(a, b, rel_tol=0, abs_tol=1e-12), (a,b)
    else:
        assert a == b


def trajectory_stats(rows):
    used = [r for r in rows if r['moves'] or r['stop']]
    kept = [r for r in used if r['moves']]
    assert all(r['size'] <= r['base_size'] for r in rows)
    assert all(not r['moves'] and not r['stop'] for r in rows if r['reason'] in ('bytes','quality'))
    for r in rows:
        m = r['moves']
        assert (len(m) <= r['visited'] <= 32 and len({v for v,_ in m}) == len(m)
                and all(0 <= v < 320*256 and d in (-1,1) for v,d in m))
        if r['stop']:
            assert not r['earlier'] and len(m) == r['planned'] == r['visited'] < 32
    n = [len(r['moves']) for r in kept]
    return dict(images=len(rows), usable=len(used), nonempty=len(kept),
                reasons=dict(Counter(r['reason'] for r in rows)),
                stops=sum(r['stop'] for r in used), earlier=sum(r['earlier'] for r in kept),
                edits=sum(n), mean=float(np.mean(n)), median=float(np.median(n)),
                base_bytes=sum(r['base_size'] for r in rows), bytes=sum(r['size'] for r in rows),
                histogram=dict(sorted(Counter(n).items())))


def check_model(student, path, seed, data, parts):
    cfg, best = read(student/'config.json'), read(student/'chosen.json')
    history = [json.loads(line) for line in (student/'progress.jsonl').read_text().splitlines()]
    assert cfg['seed'] == seed and cfg['dev_group'] == 'val'
    assert len(history) == cfg['epochs'] + 1 == 33 and [r['epoch'] for r in history] == list(range(33))
    assert min(history[1:],key=lambda r:r['nll']) == best
    train = [n for n in parts['fit'] if data[n]['moves'] or data[n]['stop']]
    assert cfg['train_names'] == train and cfg['dev_names'] == parts['val']
    assert cfg['train_edits'] == sum(len(data[n]['moves']) for n in train)
    assert cfg['train_stop'] == sum(data[n]['stop'] for n in train)
    for k in ('policy','train'):
        file = Path(__file__).with_name('policy.py' if k == 'policy' else 'train_bc.py')
        assert cfg[k+'_sha'] == digest(file)
    ckpt = digest(student/'chosen.pt')
    im = read(path/'imitation.json')
    for condition in ['untrained','distilled','frequency']:
        rows = im[condition]['per_image']
        assert [r['name'] for r in rows] == parts['hold']
        assert im[condition]['summary']['moves'] == sum(len(data[n]['moves']) for n in parts['hold'])
    return dict(seed=seed, sha256=ckpt, epoch=best['epoch'], nll=best['nll'],
                nll_initial=history[0]['nll'], nll_last=history[-1]['nll'],
                seconds=history[-1]['seconds'], forced=im['distilled']['forced_metrics'],
                free=im['distilled']['summary'])


def rows_by_key(folder):
    rows = read(folder/'rows.json')
    config = read(folder/'config.json')
    index = {(r['method'],r['name']):r for r in rows}
    assert len(index) == len(rows) == len(config['names']) * (len(config['variants'])+1)
    for r in rows:
        base = index['L',r['name']]
        assert r['size'] <= base['size']
        assert (r['reason'] == 'bytes') == (r.get('trial_bytes',0) > base['size'])
        if r['reason'] in ('stop','bytes'):
            assert r['sha'] == base['sha'] and r['edits'] == 0
        else:
            assert r.get('trial_sha',r['sha']) == r['sha'] and r['attempted'] == r['edits']
        f = folder / 'frames' / (Path(r['name']).stem + '_' + r['method'] + '.flx')
        if (folder/'frames').exists():
            assert f.stat().st_size == r['size'] and digest(f) == r['sha']
            assert f.read_bytes()[:4] == b'FLX1'
    return index


def action_counts(table, tag, data, names, sent=False):
    out = Counter()
    for name in names:
        r = table[tag+'_32',name]
        truth = [tuple(m) for m in data[name]['moves']]
        guess = [] if sent and r['reason']=='bytes' else [tuple(m) for m in r['action_list']]
        pairs = list(zip(guess,truth))
        out.update(dict(images=1, moves=len(truth), taken=len(guess),
                        first=int(bool(pairs) and guess[0]==truth[0]),
                        first_cell=int(bool(pairs) and guess[0][0]%256==truth[0][0]%256),
                        ordered=sum(g==t for g,t in pairs), cell=sum(g[0]%256==t[0]%256 for g,t in pairs),
                        overlap=len(set(guess)&set(truth)),
                        reversed=len({(p,-d) for p,d in guess}&set(truth))))
    return dict(out)


def verify_hints(root, data, names, student_sha):
    path = root/'hints'
    cfg = read(path/'config.json')
    assert cfg['weights_sha'] == student_sha and cfg['group']=='hold' and cfg['teacher_hints']
    assert cfg['script_sha'] == digest(Path(__file__).with_name('teacher_hints.py'))
    assert cfg['rows_sha'] == digest(root/'frames-hold'/'rows.json')
    assert cfg['labels_sha'] == digest(root/'encoded'/'labels.json')
    rows = read(path/'audit.json')
    assert len(rows)==6*len(names)
    additional = read(path/'address.json')
    assert additional['source_sha']==digest(Path(__file__).with_name('address_check.py'))
    assert additional['hints_sha']==digest(path/'audit.json')
    assert additional['labels_sha']==cfg['labels_sha'] and additional['weights_sha']==student_sha
    assert len(additional['rows'])==2*len(names)
    rows += additional['rows']
    reference = {(r['name'],r['method']):r for r in read(root/'audit-hold'/'audit.json')}
    for row in rows:
        k, n = row['method'], row['name']
        assert n in names
        seq = row['moves']
        truth = data[n]['moves']
        if k in ('L','G32'):
            assert row==reference[n,k]
        elif k=='Short':
            assert seq==reference[n,'BC_32']['moves'][:len(truth)]
        elif k=='Channels':
            assert [p//256 for p,_ in seq]==[p//256 for p,_ in truth]
        elif k=='Length':
            prefix = reference[n,'BC_32']['moves'][:len(truth)]
            assert len(seq)==len(truth) and seq[:len(prefix)]==prefix
        elif k=='Cells':
            assert [p%256 for p,_ in seq]==[p%256 for p,_ in truth]
        else:
            assert k in ('Address','RoundSign')
            assert [p for p,_ in seq]==[p for p,_ in truth]
        assert len(set(p for p,_ in seq))==len(seq)
    tab = summarize(rows)
    for k,s in tab['methods'].items():
        selected=[r for r in rows if r['method']==k]
        s['ordered']=sum(g==m for r in selected for g,m in zip(r['moves'],data[r['name']]['moves']))
        s['overlap']=sum(len(set(map(tuple,r['moves']))&set(map(tuple,data[r['name']]['moves']))) for r in selected)
    old = read(path/'hints.json')
    check_numeric(old,dict(tab,methods={k:tab['methods'][k] for k in old['methods']}))
    return tab['methods']


def run(root, refs):
    parts = groups(refs/'split.json')
    data = read(root/'encoded'/'labels.json')
    assert set(data) == set(sum(parts.values(), []))
    dev = read_dev(refs/'path.csv', refs/'details.csv')
    assert all(all(data[n][k] == v for k,v in lab.items()) for n,lab in dev.items())
    assert all(data[n]['name'] == n and data[n]['group'] == k for k in parts for n in parts[k])
    result = dict(labels_sha=digest(root/'encoded'/'labels.json'),
                  trajectories={k:trajectory_stats([data[n] for n in ns]) for k,ns in parts.items()})
    names = parts['hold']
    source = [root/'student', root/'repeats'/'2718', root/'repeats'/'3141']
    seeds = [1729,2718,3141]
    models = [check_model(s, s if i else root, seeds[i],data,parts) for i,s in enumerate(source)]
    result['students'] = models
    primary = rows_by_key(root/'frames-hold')
    val = rows_by_key(root/'frames-val')
    other = rows_by_key(root/'repeats'/'frames-hold')
    ablation = rows_by_key(root/'ablation')
    for k, table in (('val',val),('hold',primary)):
        for n in parts[k]:
            assert table['L',n]['sha'] == data[n]['original_sha']
        audit = read(root/('audit-'+k)/'audit.json')
        recomputed = summarize(audit)
        saved = read(root/('audit-'+k)/'paired.json')
        assert saved.pop('sha256') == digest(root/('audit-'+k)/'audit.json')
        check_numeric(saved, recomputed)
        assert len(audit) == 17*len(parts[k])
        for r in audit:
            if (r['method'],r['name']) in table:
                assert table[r['method'],r['name']]['sha'] == r['sent']['sha']
    for n in names:
        assert primary['L',n]['sha'] == other['L',n]['sha'] == ablation['L',n]['sha']
        for cap in (8,32):
            key = 'BC_'+str(cap)
            assert primary[key,n]['sha'] == ablation[key,n]['sha']
            assert primary[key,n]['action_list'] == ablation[key,n]['action_list']
    full = [('BC',primary),('S2718',other),('S3141',other)]
    for i, (tag, table) in enumerate(full):
        folder = root/('repeats' if i else '.')/'frames-hold'
        assert read(folder/'config.json')['weights'][tag]['sha'] == models[i]['sha256']
        imitation = read((source[i] if i else root)/'imitation.json')
        guessed = imitation['distilled']['per_image']
        models[i]['batch_changed_paths'] = sum(guess['guess'] != table[tag+'_32',n]['action_list']
                                               for guess,n in zip(guessed,names))
        models[i]['single'] = action_counts(table, tag, data, names)
        models[i]['delivered'] = action_counts(table, tag, data, names, sent=True)
    result['init_single'] = action_counts(primary, 'Init', data, names)
    result['hints'] = verify_hints(root, data, names, models[0]['sha256'])
    all_hints = read(root/'hints/audit.json')+read(root/'hints/address.json')['rows']
    by_method = {(r['method'],r['name']):r for r in all_hints}
    boot = np.random.default_rng(1729).integers(0,len(names),(10000,len(names)))
    result['hint_pairs'] = {}
    for method, ref in (('Address','Cells'),('Address','Channels'),('Address','RoundSign'),
                        ('Cells','Length'),('Channels','Length'),('G32','Address')):
        result['hint_pairs'][method+'-'+ref] = {
            stage:difference([by_method[ref,n][stage]['sse'] for n in names],
                             [by_method[method,n][stage]['sse'] for n in names],boot)
            for stage in ('raw','sent')}
    verified = read(root/'verified.json')
    assert verified['synthesis_calls_during_encoding']==0
    assert verified['checked_packets']==66 and verified['checkpoint']==models[0]['sha256']
    assert [v['cap'] for v in verified['trials']]==list(range(33))
    for v in verified['trials']:
        assert len(v['actions'])<=v['cap'] and v['size']<=verified['reference_size']
        if v['cap'] in (1,4,8,16,32):
            r = val['BC_'+str(v['cap']), verified['name']]
            assert v['sha']==r['sha'] and v['trial_sha']==r['trial_sha']
    conditional = read(root/'conditional.json')
    for i,(tag,_) in enumerate(full):
        assert conditional[tag]['sha256']==models[i]['sha256']
        a = conditional[tag]['all']
        assert a['n']==result['trajectories']['hold']['edits']
        assert all(sum(rec[k] for rec in conditional[tag]['by_image'].values())==v for k,v in a.items())
    result['frame_records'] = sum(len(tab) for tab in (primary,val,other,ablation))
    result['local_only_path_changes'] = {n:sum(ablation['BC_'+str(n),q]['action_list']!=ablation['BCLocal_'+str(n),q]['action_list'] for q in names) for n in (8,32)}
    feedback = read(root/'feedback.json')
    assert feedback['weights']==models[0]['sha256'] and feedback['images']==len(names)
    assert all(v['steps_checked']==int(k)*len(names) for k,v in feedback['budgets'].items())
    result['feedback_changed_final'] = {k:v['changed_final'] for k,v in feedback['budgets'].items()}
    base = [primary['L',n]['sse'] for n in names]
    bg = sum(primary['L',n]['bg'] for n in names)
    size = sum(primary['L',n]['size'] for n in names)
    index = np.random.default_rng(1729).integers(0, len(names), (10000,len(names)))
    round_rows = { (r['method'],r['name']):r for r in read(root/'audit-hold'/'audit.json') }
    measurements = read(root/'timing.json')
    assert measurements['script_sha']==digest(Path(__file__).with_name('time_encoder.py'))
    assert measurements['sha256']==models[0]['sha256'] and measurements['synthesis_calls']==0
    assert measurements['rows_sha']==digest(root/'frames-hold'/'rows.json')
    assert len(measurements['records'])==6*len(names)
    for row in measurements['records']:
        src = primary[row['method'],row['name']]
        assert row['sha']==src['sha'] and row['attempted']==src['attempted']
    for key, block in measurements['variants'].items():
        records = [r for r in measurements['records'] if r['method']==key]
        assert [r['name'] for r in records]==names
        for k, field in [('seconds','including_base'),('rollout','policy')]:
            check_numeric(float(np.mean([r[k] for r in records])*1000),block[field]['mean_ms'])
    result['timings'] = measurements['variants']
    traces = read(root/'traces.json')
    assert traces['source_sha']==digest(Path(__file__).with_name('trace_teacher.py'))
    assert traces['config_sha']==digest(refs/'frozen.json')
    assert traces['labels_sha']==result['labels_sha'] and len(traces['examples'])==6
    for ex in traces['examples']:
        label=data[ex['name']]
        assert label['group']=='fit' and ex['sha']==label['teacher_sha']
        moves = [[m['channel']*256+m['cell'],m['delta']] for m in ex['edits'] if m['kept']]
        assert moves==label['moves'] and len(ex['edits'])==label['visited']
        assert ex['kept']==len(moves) and ex['reason']==label['reason']
        assert ex['size']==label['size'] and ex['base']==label['base_size']
        assert all(m['kept']==(j<len(moves)) for j,m in enumerate(ex['edits']))
    result['caps'] = {}
    for cap in (1,4,8,16,32):
        runs = [[table[tag+'_'+str(cap),n] for n in names] for tag,table in full]
        errors = np.array([[r['sse'] for r in run] for run in runs])
        mean = errors.mean(0)
        paths = [r for run in runs for r in run]
        target = difference(base, mean, index)
        target.update(per_seed=[difference(base,row,index) for row in errors],
                      vs_round=difference([round_rows['Round_'+str(cap),n]['sent']['sse'] for n in names],
                                          mean, index),
                      bg_delta=10*math.log10(3*bg/sum(r['bg'] for r in paths)),
                      byte_delta_all=sum(r['size'] for r in paths)-size*3,
                      changed=sum(r['edits']>0 for r in paths), count=len(paths),
                      fallback=sum(r['reason']=='bytes' for r in paths),
                      zero_actions=sum(not r['attempted'] for r in paths),
                      edits=sum(r['edits'] for r in paths), attempted=sum(r['attempted'] for r in paths))
        result['caps'][cap] = target
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--refs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = run(a.run, a.refs)
    a.out.write_text(json.dumps(result,allow_nan=False,indent=2))
    print('All checks passed', digest(a.out))
