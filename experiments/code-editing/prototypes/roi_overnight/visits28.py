"""Collect all 32 edit decisions, then relabel a uniform 20% via frozen G32.

Record the first stop that would have occurred for diagnosis. Neither the base
STOP nor the learned early stop alters the training rollout. Normal inference
retains both. G32 sees only the current state and not the planned suffix.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from shared28 import from_checkpoint, unpack, fix_precision, stamp
from halt import PrefixPolicy
from labels import groups, digest, FROZEN_SHA
from targets import scene_input

CAP = 32


def sample_decisions(paths, seed):
    keys = [(name, t) for name, path in paths.items()
            for t in range(min(len(path) + 1, CAP))]
    # Uniform without replacement across the whole round. Round halves up.
    assert all(len(p)==CAP for p in paths.values())
    count = (len(keys) + 2) // 5
    chosen = {name: [] for name in paths}
    for name, t in random.Random(seed).sample(keys, count):
        chosen[name].append(t)
    for times in chosen.values():
        times.sort()
    return chosen, len(keys), count


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


@torch.no_grad()
def force32(policy,inp):
    assert bool(inp.roi.any()) and len(inp.q)==1
    scene=policy.prepare(inp)
    q=scene.q0
    edits=[]
    flags=[]
    for _ in range(CAP):
        pred=policy.predict(scene,q,CAP)
        values,j=pred.logits.flatten(1).max(1)
        move=unpack(j)
        flags.append(torch.stack([pred.stop>=0,~values.isfinite()],-1))
        edits.append(torch.stack(move,1))
        q=q.flatten(1).scatter_add(1,move.index[:,None],move.delta[:,None].to(q)).view_as(q)
    stop,invalid=torch.cat(flags,0).T.tolist()
    assert not any(invalid)
    return torch.cat(edits,0).tolist(),q,stop.index(True) if any(stop) else CAP


@torch.no_grad()
def rollouts(policy, names, labels, cache, device):
    """Follow the same argmax edit but ignore both STOP logits only during collection."""
    paths = {}
    normal_stops = {}
    for j, name in enumerate(names):
        f = cache / 'fit' / Path(name).with_suffix('.pt')
        assert labels[name]['group'] == 'fit' and digest(f) == labels[name]['cache_sha']
        data = torch.load(f, map_location='cpu', weights_only=True)
        inp = scene_input({k: v[None].to(device) for k, v in data.items()}, [0])
        assert inp.roi.any()
        path, final, normal = force32(policy,inp)
        normal_stops[name] = normal
        assert len({i for i, s in path}) == len(path) <= CAP
        q = inp.q.contiguous().clone()
        for i, s in path:
            assert 0 <= i < q.numel() and abs(s) == 1
            q.view(-1)[i] += s
        assert torch.equal(q, final)
        paths[name] = path
        if (j + 1) % 100 == 0:
            print('ROLLOUT', j+1, len(names), flush=True)
    return paths, normal_stops


@torch.no_grad()
def run(a):
    fix_precision()
    import collect as original
    begin = time.monotonic()
    device = original.DEVICE
    labels = json.loads((a.cache / 'labels.json').read_text())
    assert digest(a.config) == FROZEN_SHA
    split = groups()
    names = [n for n in split['fit'] if labels[n]['moves']]
    assert len(names) == 563 and not set(names).intersection(split['hold'] + split['val'])
    root = a.out
    (root / 'fit').mkdir(exist_ok=True, parents=True)
    student = from_checkpoint(a.student, device)
    assert isinstance(student, PrefixPolicy)
    meta = dict(student=digest(a.student), config=FROZEN_SHA,
                labels=digest(a.cache / 'labels.json'), names=names,
                code=digest(__file__), teacher_code=digest(original.__file__),
                groups=['fit'], seed=a.seed, caps=[CAP], fraction=0.20, allow_early_stop=False,
                initial=False, sampled_initial=True, old=False, torch=str(torch.__version__))
    manifest = root / 'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == meta
    else:
        write_json(manifest, meta)
    plan = root / 'plan.json'
    if plan.exists():
        saved_plan = json.loads(plan.read_text())
        paths, normal = saved_plan['paths'], saved_plan['normal_stops']
        assert list(paths) == names
    else:
        paths, normal = rollouts(student, names, labels, a.cache, device)
    times, pop, count = sample_decisions(paths, a.seed)
    spec = dict(paths=paths, normal_stops=normal, times=times, visited=pop, selected=count, seed=a.seed,
                student=meta['student'])
    if plan.exists():
        assert json.loads(plan.read_text()) == spec
    else:
        write_json(plan, spec)
    current = dict(images=len(names), visited=pop, selected=count,
                   moves=sum(map(len, paths.values())), ratio=count/pop,
                   sampled_images=sum(bool(ts) for ts in times.values()),
                   student_stop=sum(len(p) < CAP for p in paths.values()),
                   natural_length=sum(normal.values())/len(normal),
                   beyond_natural=sum(t>normal[n] for n in names for t in times[n]),
                   late=sum(t>=16 for n in names for t in times[n]))
    print('SAMPLE', current, flush=True)
    model, db = original.Model('L'), original.train_images()
    expert = original.load_policy(a.config, 'G32', root=Path('.'))
    opts = expert[1]
    assert (opts.direct, opts.saving, opts.world, opts.steps, opts.refresh, opts.max_passes) == (
        64, 8, 'gradient', 32, 8, 4)
    current.update(states=0, origins=0, stops=0, matches=0, sampled_stop=0,
                   off_path=0, matches_after_first=0, max_origin_error=0.)
    for j, name in enumerate(names):
        out = root / 'fit' / Path(name).with_suffix('.pt')
        path, ts = paths[name], times[name]
        rec = dict(name=name, cap=CAP, student=meta['student'], path=path, times=ts)
        if out.exists():
            item = torch.load(out, weights_only=True, map_location='cpu')
            assert all(item[k] == v for k, v in rec.items())
        else:
            item = dict(rec, check=None)
            if ts:
                s0, _, h = original.prepare(model, db, name)
                cached = torch.load(a.cache / 'fit' / out.name, map_location='cpu', weights_only=True)
                assert s0.q.cpu().equal(cached['y'][None].round())
                assert s0.core.cpu().bool().equal(cached['roi'][None].bool())
                r0 = original.estimated_bits(model.net, s0)[:, None]
                records = []
                for t in ts:
                    q = original.update(s0.q, path[:t])
                    assert int(q.ne(s0.q).sum()) == t
                    obs = original.query(model.net, s0, q, h, r0, CAP-t, expert)
                    if t == 0:
                        ref = torch.load(a.soft / 'fit' / out.name, map_location='cpu', weights_only=True)
                        item['check'] = original.check_origin(obs, ref)
                    # Do not store privileged reconstruction, gradients or future targets.
                    records.append({k: obs[k] for k in ('ids', 'logits', 'stop_logit', 'stop')})
                item.update({k: torch.stack([r[k] for r in records]) for k in records[0]})
            torch.save(item, out.with_suffix('.part'))
            out.with_suffix('.part').replace(out)
        if 0 in ts:
            ck = item['check']
            assert ck['support'] and ck['same'] and ck['max_abs'] < .005
            current['max_origin_error'] = max(current['max_origin_error'], ck['max_abs'])
        for k, t in enumerate(ts):
            stop = bool(item['stop'][k])
            ended = t == len(path)
            if ended:
                same = stop
            else:
                i, d = path[t]
                same = not stop and i % 256 * 640 + i // 256 * 2 + int(d > 0) == int(
                    item['ids'][k, item['logits'][k].argmax()])
            current['states'] += 1
            current['origins'] += int(t == 0)
            current['stops'] += int(stop)
            current['sampled_stop'] += int(ended)
            current['matches'] += int(same)
            current['matches_after_first'] += int(same and t > 0)
            current['off_path'] += int(sorted(path[:t]) != sorted(labels[name]['moves'][:t]))
        if j == 0 or (j + 1) % 32 == 0 or j+1 == len(names):
            print('QUERY', j+1, len(names), current['states'], count,
                  'seconds', round(time.monotonic()-begin, 1), flush=True)
    assert current['states'] == count
    status = dict(totals={'fit': current}, manifest=digest(manifest), plan=digest(plan),
                  seconds=time.monotonic()-begin, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write_json(root / 'complete.json', status)
    print('DONE', status, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('cache', 'soft', 'config', 'student', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    run(parser.parse_args())
