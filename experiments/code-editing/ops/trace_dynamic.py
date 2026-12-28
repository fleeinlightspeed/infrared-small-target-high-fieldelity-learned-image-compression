"""Offline diagnostics only. Evaluate every prefix after fixing and verifying S24.

This instrumented replay is intentionally separate from deployment. Neither
counterfactual choices nor measured prefix outcomes are fed into the policy.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import apply_moves, regions
from base import HERE, Images, Model, sha
from dynamic_codec import load_manifest, make_scene, make_table, select
from dynamic_policy import trajectory, readout, signals
from edit_world import advance, begin, weighted
from eval_dynamic import sources
from pack import Coder
from policy_data import label, partitions, train_images, train_labels
from policy_metrics import score
from response_policy import indicators, valid_moves
from search import luma


def read(path):
    return json.loads(path.read_text())


def choices(obs, form, trace, steps):
    """Compare at the same visited state. Index zero is STOP."""
    state = begin(obs)
    origin = form.origin[:, None]
    rate_time = torch.zeros_like(origin, dtype=torch.bool)
    rate_time[..., 9:13] = True
    data = []
    for t, tick in enumerate(trace):
        left = steps-t
        valid = valid_moves(obs, state, left)
        actual = signals(obs, state, left)
        pred = readout(form, actual, valid)[0, 0]
        keep = readout(form, origin, valid)[0, 0]
        no_err = readout(form, torch.where(rate_time, actual, origin), valid)[0, 0]
        no_cost = readout(form, torch.where(rate_time, origin, actual), valid)[0, 0]
        best = int(pred.argmax())
        assert best == int(tick.choice[0, 0])
        earlier = torch.arange(len(keep), device=keep.device) < best
        above = (keep > keep[best]) | (earlier & (keep == keep[best]))
        rec = dict(step=t+1, choice=best, freeze=int(keep.argmax()), no_error=int(no_err.argmax()),
                   no_budget=int(no_cost.argmax()), rank=1+int(above.sum()), valid=int(valid.sum()),
                   logit=float(pred[best]), stop=float(pred[0]), initial=float(keep[best]),
                   bit_estimate=float(tick.spent[0, 0]), predicted_w=float(weighted(tick.error[0, 0])))
        if t == 0:
            assert rec['rank'] == 1 and rec['freeze'] == rec['no_error'] == rec['no_budget'] == best
        if best:
            k = best-1
            rec.update(position=int(obs.ids[0, k]), delta=int(obs.delta[0, k]),
                       saving=bool(obs.features[0, k, 10]), symbol_bits=float(obs.rate[0, k]))
        data.append(rec)
        state = advance(obs, state, tick.choice)
        assert torch.equal(state.error, tick.error) and torch.equal(state.spent, tick.spent)
    return data


def prepare(net, scene, policy, ref):
    """All decisions and the exact prefix are fixed before any post-hoc measurement."""
    actor, opts, templates = policy
    assert opts.steps == 24 and opts.rounds == 1 and opts.mode == 'dynamic'
    assert opts.spatial and opts.selection == 'last' and not opts.feedback
    if not scene.state.core.any():
        assert ref['decisions'] == ref['planned'] == ref['attempted'] == ref['edits'] == 0
        return None, [], [], 0
    obs = make_table(net, scene, opts, templates)
    trace, form = trajectory(obs, actor, opts.steps)
    paths = indicators(trace, obs.valid.shape[1])[:, 0, 0]
    base = obs.distortion.initial[0]
    index, risk = select(trace, paths, form, base, opts)
    assert risk is None
    proposed = int(paths[index-1].sum()) if index else 0
    assert ref['attempted'] == proposed and ref['planned'] == int(paths[-1].sum())
    assert len(trace) == ref['decisions']
    actions = choices(obs, form, trace, opts.steps)
    positions = [a['position'] for a in actions if a['choice']]
    assert len(set(positions)) == len(positions) == ref['planned']
    symbols = dict(ids=obs.ids, delta=obs.delta)
    qs = [apply_moves(scene.state.q, symbols, v[None]) for v in paths[:len(positions)]]
    return base, actions, qs, proposed


def evaluate_prefix(scene, coder, q, i, base, name, truth, image, core):
    # Deliberately encode even failed candidates in this diagnostic.
    assert int((q-scene.state.q).abs().sum()) == i
    assert int((q-scene.state.q).abs().max()) == 1
    data = coder.encode(q, scene.r)
    y, z, rec, dy, idx = coder.decode(data)
    assert (dy, idx) == (1., 0) and y.equal(q) and z.equal(scene.r)
    assert data[:4] == b'FLX1'
    # Use the original encoder-side guard and decoded luma for reported errors.
    net = coder.m.net
    _, _, corr = net.tca(scene.h, q)
    reconstruction = net.g_s(q+.5*corr.tanh()).clamp(0, 1)
    gap = float((reconstruction-rec).abs().max())
    assert gap < 2.e-4
    err = luma(reconstruction)-luma(image)
    measured = (regions(scene.state)*err.square()[:, None]).sum((0, 2, 3))
    delta = float(weighted(measured)-weighted(base))
    guard = delta < 0 and bool(measured[3] <= base[3]*1.01)
    r = score(name, 'prefix', image, core, truth, data, rec, i)
    result = {k:r[k] for k in ('sha','luma_sha','size','sse','bg','pred_sse')}
    result.update(step=i, gap=gap, guard=guard, delta_w=delta, within=len(data) <= len(scene.packet))
    return result


def inspect(scene, coder, policy, db_labels, name, standard, ref):
    assert sha(scene.packet) == standard['sha']
    base, actions, states, index = prepare(coder.m.net, scene, policy, ref)
    gt = label(db_labels, name)
    results = [evaluate_prefix(scene, coder, q, i, base, name, gt, scene.state.image, scene.state.core)
               for i, q in enumerate(states, 1)]
    reason = 'stop'
    if index:
        item = results[index-1]
        assert item['delta_w'] == ref['guard_delta']
        reason = 'quality' if not item['guard'] else ('bytes' if not item['within'] else 'accepted')
        assert ref['trial_bytes'] == (item['size'] if item['guard'] else 0)
    final = results[index-1] if reason == 'accepted' else standard
    assert reason == ref['reason']
    assert all(final[k] == ref[k] for k in ('sha','size','sse','bg','luma_sha','pred_sse'))
    return dict(name=name, base=standard['sha'], sha=ref['sha'], attempted=index,
                edits=ref['edits'], reason=reason, initial_w=None if base is None else float(weighted(base)),
                actions=actions, prefixes=results)


@torch.no_grad()
def run(a):
    meta = read(a.run/'config.json')
    assert meta['split'] in ('test', 'val') and not meta['shared'] and meta['dy'] == 1
    assert sha(a.config.read_bytes()) == meta['config_sha256'] == a.lock
    assert meta['config'] == read(a.config) and meta['source'] == sources()
    names = meta['names']
    test = meta['split'] == 'test'
    assert names == partitions()[meta['split']][:len(names)]
    if test:
        assert len(names) == 664
    rows = {(r['name'], r['method']): r for r in read(a.run/'rows.json')}
    db = Images() if test else train_images()
    labels = zipfile.ZipFile(HERE/'inputs/gt.zip') if test else train_labels(a.masks)
    policy = load_manifest(a.config, a.root, 'S24')['S24']
    model = Model('L')
    coder = Coder(model)
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = dict(split=meta['split'], names=names, config=a.lock, method='S24',
                    script=sha(Path(__file__).read_bytes()), rows=sha((a.run/'rows.json').read_bytes()))
    path = a.out/'protocol.json'
    if path.exists():
        assert read(path) == protocol
    else:
        path.write_text(json.dumps(protocol, indent=1))
    start = time.monotonic()
    total = 0
    for i, name in enumerate(names):
        path = a.out/(Path(name).stem+'.json')
        if not path.exists():
            x, core, box = db.read([name])
            scene = make_scene(model, coder, x, core, box)
            record = inspect(scene, coder, policy, labels, name, rows[name,'L'], rows[name,'S24'])
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(record, allow_nan=False))
            os.replace(tmp, path)
        result = read(path)
        assert result['name'] == name and result['sha'] == rows[name,'S24']['sha']
        total += len(result['prefixes'])
        if (i+1) % 16 == 0 or i in (0,len(names)-1):
            print(i+1, len(names), total, name, round(time.monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'config', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--lock', required=True)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--masks', type=Path, default=Path('overnight-1227/masks'))
    run(p.parse_args())
