"""Evaluate the locked model, the last round and the P starting point.

Each model has one checkpoint across all images and cap settings. The test
dataset adapter in roi_joint.evaluate is otherwise the same packet protocol.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from run_fraction import load, stamp, write_json, check_pair
from labels import digest
from markov import HERE
import score_packets
import evaluate


def frozen_weights(work, base):
    lock = load(work/'frozen_selection.json')
    assert lock['protocol'] == digest(work/'protocol.json')
    assert lock['results'] == digest(work/'rounds.json')
    history = load(work/'rounds.json')
    protocol = load(work/'protocol.json')
    assert protocol['rounds'] == len(history)
    assert lock['primary'] == max(history, key=lambda r: r['val32'])['tag']
    assert lock['final'] == history[-1]['tag'] and lock['parent'] == 'P'
    assert protocol['parent'] == digest(base/'stop/chosen.pt')
    policy = {'P': base/'stop/chosen.pt'}
    frozen = check_pair(base/'align2/chosen.pt', policy['P'])
    for tag in (lock['primary'], lock['final']):
        policy[tag] = work/tag/'stop/chosen.pt'
        assert frozen.equal(check_pair(work/tag/'action/chosen.pt', policy[tag]))
    assert all(digest(f) == lock['checkpoints'][t] for t, f in policy.items())
    return lock, policy


def run(a):
    work, base = a.work.resolve(), a.base.resolve()
    lock, policy = frozen_weights(work, base)
    meta = dict(selection=digest(work/'frozen_selection.json'), sources={
        Path(m.__file__).name: digest(m.__file__) for m in
        (evaluate, score_packets, sys.modules[__name__])})
    marker = work/'evaluation_lock.json'
    if marker.exists():
        assert meta == load(marker)
    else:
        write_json(marker, meta)
    for split in ('hold', 'test'):
        out = work/split
        args = SimpleNamespace(group=split, out=out, limit=0,
                               steps=lock[split+'_steps'],
                               weights=[t+'='+str(f) for t,f in policy.items()],
                               masks=Path('overnight-1227/masks'))
        stamp('EVALUATE', split, list(policy), args.steps)
        score_packets.run(args)
        cfg = load(out/'config.json')
        assert cfg['weights'] == {t: digest(f) for t, f in policy.items()}
        assert len(cfg['names']) == (64 if split == 'hold' else 664)
        rows = load(out/'rows.json')
        if split == 'hold':
            prior = {(r['name'],r['method']): r for r in load(base/'holdRound_out/rows.json')}
            for r in rows:
                if r['method'] == 'L' or r['method'].startswith('P_'):
                    old = prior[r['name'], r['method']]
                    for key in ('sha','sse','bg','size','edits','attempted','action_list'):
                        assert old[key] == r[key], (key,r['name'],r['method'])
        stamp('SCORED', split, len(rows), digest(out/'rows.json'))
    assert load(work/'frozen_selection.json') == lock


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('work', 'base'):
        p.add_argument('--'+arg, required=True, type=Path)
    run(p.parse_args())
