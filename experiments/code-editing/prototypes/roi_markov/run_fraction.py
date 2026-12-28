"""Run consecutive 30% DAgger rounds using full aggregation and learned stopping.

From the original training root, pass --base for the previous P run and
--work for this new experiment. The training inputs never include hold or test.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys

import torch

from collect_fraction import sample_decisions, write_json
from labels import digest, groups, FROZEN_SHA
from markov import HERE


def load(path):
    return json.loads(path.read_text())


def stamp(*items):
    print(dt.datetime.now().astimezone().isoformat(timespec='seconds'), *items, flush=True)


def stage(out, tag, script, args, evidence):
    """Never overwrite a finished stage or silently change a run configuration."""
    argv = [sys.executable, '-u', str(HERE/script), *map(str, args)]
    command = out / (tag+'.json')
    manifest = dict(argv=argv, sha256=digest(HERE/script))
    if command.exists():
        assert load(command) == manifest, command
    else:
        write_json(command, manifest)
    marker = out / (tag+'.ok')
    if marker.exists():
        assert marker.read_text().strip() == digest(evidence), marker
        return
    stamp(out.name, tag, 'begin')
    with (out / (tag+'.log')).open('a') as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
    marker.write_text(digest(evidence)+'\n')
    stamp(out.name, tag, 'complete')


def check_pair(base, policy):
    """Check that stopping cannot have changed the base network."""
    action, deployed = [torch.load(p, weights_only=True, map_location='cpu')
                        for p in (base, policy)]
    assert action['arch'] == dict(kind='aligned', width=24)
    assert deployed['arch'] == dict(kind='prefix', base=action['arch'])
    for k, value in action['weights'].items():
        assert value.equal(deployed['weights']['base.' + k]), k
    return action['weights']['kernel']


def check_plan(folder, student, seed, files):
    stat = load(folder/'complete.json')
    meta = load(folder/'manifest.json')
    plan = load(folder/'plan.json')
    assert digest(folder/'manifest.json') == stat['manifest']
    assert digest(folder/'plan.json') == stat['plan']
    assert meta['student'] == plan['student'] == digest(student)
    assert meta['seed'] == plan['seed'] == seed
    assert meta['config'] == FROZEN_SHA and meta['groups'] == ['fit']
    assert meta['names'] == list(plan['paths']) == files
    times, visited, count = sample_decisions(plan['paths'], seed)
    tally = stat['totals']['fit']
    assert times == plan['times']
    assert visited == tally['visited'] == plan['visited']
    assert count == tally['states'] == tally['selected'] == plan['selected']
    return tally


def run(a):
    torch.set_num_threads(2)
    work, base = a.work.resolve(), a.base.resolve()
    cfg = work/'code/refs/frozen.json'
    assert digest(cfg) == FROZEN_SHA and work != base
    assert (work/'code/prototypes/roi_markov').resolve() == HERE
    action, student = base/'align2/chosen.pt', base/'stop/chosen.pt'
    frozen = check_pair(action, student)
    split = groups()
    labels = load(base/'encoded/labels.json')
    files = [n for n in split['fit'] if labels[n]['moves']]
    assert len(files) == 563
    schedule = [12 if i<a.long_from else 30 for i in range(1,a.rounds+1)]
    settings = dict(parent=digest(student), parent_action=digest(action),
                    teacher=FROZEN_SHA, rounds=a.rounds, cap=32, fraction=0.30,
                    aggregation='original demonstrations plus every sampled visit in rounds 1..r',
                    rollout='learned stop, initial and voluntary stop included, no forced terminal',
                    actions='warm start from preceding base, AdamW, lr 0.0012, T=2',
                    action_epochs=schedule,
                    stop='same endpoint supervision, fresh 60-epoch binary classifier',
                    model_selection='maximum validation gain at 32 steps, earlier round on tie',
                    secondary='final round and parent P; validation also at 8 steps',
                    measurements='pool target SSE following per-file byte guard',
                    script=digest(__file__))
    if (work/'protocol12.json').exists():
        old = load(work/'protocol12.json')
        for key in old.keys()-{'actions','script'}:
            assert settings[key] == old[key]
        settings['earlier_protocol'] = digest(work/'protocol12.json')
        settings['amendment'] = 'User increased action epochs before training round 4. Existing samples retained.'
    if (work/'protocol.json').exists():
        assert load(work/'protocol.json') == settings
    else:
        write_json(work/'protocol.json', settings)
    common = ['--cache', base/'encoded', '--soft', base/'soft']
    pool, summaries = [], []
    total = 0
    for i in range(1, a.rounds + 1):
        epochs = schedule[i-1]
        tag = 'R%02d' % i
        out = work/tag
        out.mkdir(exist_ok=True)
        sample = out/'visits'
        # The first collection can be launched separately. Verify the entire
        # population, seed, weights, teacher identity and sampling mask below.
        if not (sample/'complete.json').exists():
            stage(out, 'collect', 'collect_fraction.py',
                  [*common, '--config', cfg, '--student', student,
                   '--out', sample, '--seed', 30100+i], sample/'complete.json')
        tally = check_plan(sample, student, 30100+i, files)
        pool.append(sample)
        total += tally['selected']
        stamp(tag, 'labels', tally, 'cumulative', total)
        stage(out, 'pack', 'pack_labels.py', [sample, out/'labels.pt'], out/'labels.pt')
        next_action = out/'action/chosen.pt'
        stage(out, 'fit', 'fit.py',
              [*common, '--out', out/'action', '--kind', 'aligned', '--width', 24,
               '--init', action, '--visited', *pool, '--aggregate', '--seed', 1729+i,
               '--epochs', epochs, '--lr', 0.0012, '--batch', 24, '--share', 4, '--temperature', 2],
              next_action)
        meta = load(out/'action/config.json')
        assert meta['train_names'] == files and meta['val_names'] == split['val']
        assert meta['start'] == digest(action) and meta['args']['aggregate']
        assert meta['student_states'] == total and meta['offline'] == 10844
        assert meta['per_epoch'] == total + 10844
        history = [json.loads(s) for s in (out/'action/progress.jsonl').read_text().splitlines()]
        assert len(history) == epochs+1 and all(row['seen'] == total+10844 for row in history[1:])
        action = next_action
        stage(out, 'snapshot', 'collect_endpoints.py',
              ['--config', cfg, '--cache', base/'encoded', '--student', action,
               '--out', out/'endpoints', '--batch', 8], out/'endpoints/complete.json')
        stage(out, 'halt', 'fit_endpoints.py',
              ['--cache', out/'endpoints', '--student', action,
               '--out', out/'stop', '--seed', 1729, '--epochs', 60], out/'stop/chosen.pt')
        student = out/'stop/chosen.pt'
        assert frozen.equal(check_pair(action, student))
        stage(out, 'score', 'score_packets.py',
              ['--group', 'val', '--out', out/'val', '--weights', tag+'='+str(student),
               '--steps', 8, 32], out/'val/summary.json')
        metrics = load(out/'val/summary.json')
        assert metrics['L']['images'] == len(split['val'])
        chosen = load(out/'action/chosen.json')
        stop = load(out/'stop/chosen.json')
        summary = dict(round=i, tag=tag, checkpoint=digest(student), cumulative=total,
                       per_epoch=total+10844, action_epochs=epochs, **tally, nll=chosen['expert']['nll'],
                       action_epoch=chosen['epoch'], stop_epoch=stop['epoch'], stop_bce=stop['val'],
                       peak_mib=max(r['peak_MiB'] for r in history),
                       val8=metrics[tag+'_8']['gain'], val32=metrics[tag+'_32']['gain'],
                       val_attempted=metrics[tag+'_32']['attempted'],
                       val_bytes=metrics[tag+'_32']['delta_bytes'])
        summaries.append(summary)
        write_json(work/'rounds.json', summaries)
        stamp('RESULT', summary)
    best = max(summaries, key=lambda r: r['val32'])
    locked = dict(primary=best['tag'], final=summaries[-1]['tag'], parent='P',
                  checkpoints={'P': settings['parent'], **{r['tag']:r['checkpoint'] for r in summaries}},
                  protocol=digest(work/'protocol.json'), results=digest(work/'rounds.json'),
                  hold_steps=[1, 4, 8, 16, 32], test_steps=[8, 32])
    write_json(work/'frozen_selection.json', locked)
    stamp('LOCKED', locked)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=6)
    p.add_argument('--long-from', type=int, default=4, help='First round with 30 action epochs')
    arg = p.parse_args()
    assert arg.rounds >= 1 and arg.long_from >= 1
    run(arg)
