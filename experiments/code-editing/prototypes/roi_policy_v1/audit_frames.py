"""Offline diagnostics of autonomous encoding. Never called from student decisions."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from labels import digest, groups
from policy import regions

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from base import Model, DEVICE, now, sha
from pack import Coder
from policy_data import label, train_labels
from policy_metrics import score, check_frame


def round_rule(y, roi, steps):
    """Largest rounding errors at the cell with the most predicted target pixels."""
    fraction = (y - y.round()).reshape(320, 256)
    areas = F.avg_pool2d(roi.float(), 16, 16).flatten()
    if not areas.any():
        return []
    cell = int(areas.argmax())
    column = fraction[:, cell]
    indices = column.abs().argsort(descending=True, stable=True)[:steps]
    return [[int(ch) * 256 + cell, int(column[ch].sign())]
            for ch in indices if column[ch] != 0]


def replay(y, roi, moves):
    """Absolute actions, fixed reference integer and no repeated addresses."""
    q0 = y.round().contiguous()
    q = q0.clone()
    assert 0 <= len(moves) <= 32 and len({p for p, _ in moves}) == len(moves)
    assert all(0 <= p < 320 * 256 and d in (-1, 1) for p, d in moves)
    count = dict(local=0, core=0, toward=0, to_zero=0, from_zero=0,
                 new_channel=0, lost_channel=0)
    if moves:
        pos, direction = torch.as_tensor(moves, device=q.device).unbind(1)
        core, local = regions(roi)
        q.view(-1)[pos] += direction.to(q)
        v = q0.flatten()[pos]
        before = q0.ne(0).flatten(2).any(2)
        after = q.ne(0).flatten(2).any(2)
        count.update(local=int(local.flatten()[pos % 256].sum()),
                     core=int(core.flatten()[pos % 256].sum()),
                     toward=int(((y.flatten()[pos]-v) * direction > 0).sum()),
                     to_zero=int((v == -direction).sum()), from_zero=int((v == 0).sum()),
                     new_channel=int((after & ~before).sum()), lost_channel=int((before & ~after).sum()))
    assert (q != q0).sum() == len(moves)
    return q, count


def row_plan(label_row, y, roi, source, budgets):
    plan = [('L', [], label_row['original_sha']), ('G32', label_row['moves'], label_row['teacher_sha'])]
    rule = round_rule(y, roi, max(budgets))
    plan.extend(('Round_' + str(b), rule[:b], None) for b in budgets)
    plan.extend((row['method'], row['action_list'], row['trial_sha'])
                for row in source if row['method'] != 'L')
    assert len({k for k, *_ in plan}) == len(plan)
    return plan


@torch.no_grad()
def run(a):
    names = groups()[a.group]
    cache = a.cache
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    labels = json.loads((cache / 'labels.json').read_text())
    all_source = [json.loads(file.read_text()) for file in a.rows]
    cfg = dict(group=a.group, names=names, budgets=a.steps, script=digest(__file__),
               rows=[digest(file) for file in a.rows], labels=digest(cache / 'labels.json'))
    config = out / 'config.json'
    if config.exists():
        assert json.loads(config.read_text()) == cfg
    else:
        config.write_text(json.dumps(cfg, indent=2))
    for data in all_source:
        assert {r['name'] for r in data} == set(names)
        assert len({(r['method'], r['name']) for r in data}) == len(data)
    coder = Coder(Model('L'))
    masks = train_labels(a.masks)
    start = now()
    result = []
    for i, name in enumerate(names):
        info = labels[name]
        assert info['group'] == a.group
        records = [r for src in all_source for r in src if r['name'] == name]
        old = {r['method']: r for r in records}
        assert all(r['sha'] == info['original_sha'] for r in records if r['method'] == 'L')
        path = cache / a.group / Path(name).with_suffix('.pt')
        assert digest(path) == info['cache_sha']
        d = torch.load(path, weights_only=True, map_location='cpu')
        d = {k: t[None].to(DEVICE) for k, t in d.items()}
        x, y, roi, z = d['image'].float()/255., d['y'], d['roi'], d['hyper']
        plan = row_plan(info, y, roi, records, a.steps)
        # No GT or image synthesis prior to freezing every trial for this image.
        chosen = {}
        unique = {}
        for key, moves, expected_sha in plan:
            q, count = replay(y, roi, moves)
            frame = coder.encode(q, z)
            token = sha(frame)
            assert expected_sha is None or token == expected_sha, (name, key)
            if token in unique:
                assert q.equal(unique[token][1])
            unique[token] = (frame, q)
            chosen[key] = (token, moves, count)
        gt = label(masks, name)
        measured = {}
        for token, (frame, q) in unique.items():
            restored = check_frame(coder, frame, q, z)
            met = score(name, '', x, roi, gt, frame, restored, int((q != y.round()).sum()))
            measured[token] = {k: met[k] for k in ('sha','size','sse','bg','target','edits','luma_sha')}
        base = measured[info['original_sha']]
        assert base['size'] == info['base_size']
        for key, (token, moves, count) in chosen.items():
            raw = measured[token]
            fallback = raw['size'] > base['size']
            sent = base if fallback else raw
            if key in old:
                r = old[key]
                assert all(sent[k] == r[k] for k in sent), (name, key, sent, r)
                assert (r['reason'] == 'bytes') == fallback
                assert r['attempted'] == raw['edits']
                assert key == 'L' or raw['size'] == r['trial_bytes']
            if key == 'G32':
                assert not fallback and sent['size'] == info['size']
            result.append(dict(name=name, method=key, moves=moves, count=count,
                               fallback=fallback, sent=sent, raw=raw))
        if (i+1) % 8 == 0 or i == 0 or i+1 == len(names):
            print(a.group, i+1, len(names), round(now()-start, 2), flush=True)
    (out/'audit.json').write_text(json.dumps(result, allow_nan=False))
    print('verified', len(result), digest(out/'audit.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--group', choices=['val','hold'], required=True)
    parser.add_argument('--rows', nargs='+', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+', default=[1,4,8,16,32])
    parser.add_argument('--masks', type=Path, default=Path('overnight-1227/masks'))
    run(parser.parse_args())
