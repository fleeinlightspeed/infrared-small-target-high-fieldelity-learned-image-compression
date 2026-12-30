"""Fit an encoder-only sequential policy on frozen single-edit responses."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from edit_world import columns, field, observe, stack_data, subset
from response_policy import ResponseActor
from response_train import Origin, Reward, collect, evaluate_world, imitate, update


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records(a):
    source = json.loads(a.split.read_text())
    names = source['train']
    assert len(names)==647 and len(source['val'])==16
    assert len(set(names+source['val']))==663
    if a.test is not None:
        test = a.test.read_text().splitlines()
        assert len(test)==664 and not set(names+source['val']) & set(test)
    return names[:583], names[583:]


def prepare(data, direct, saving):
    ix = columns(data, direct, saving)
    actual = observe(data,ix)
    gt = field(data,ix,'gt_')
    if 'est_rate' not in data:
        return actual, gt, None
    estimated = dict(data,**{k:data['est_'+k] for k in ('gram','linear','rate')})
    return observe(estimated,ix), gt, actual


def save(actor, path):
    temp = path.with_suffix('.tmp')
    torch.save({k: v.detach().cpu() for k,v in actor.state_dict().items()}, temp)
    temp.replace(path)
    return digest(path)


def train(a):
    if a.device.startswith('cuda'):
        torch.cuda.set_device(torch.device(a.device if ':' in a.device else 'cuda:0'))
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    start = time.monotonic()
    fit, hold = records(a)
    train_data = stack_data(a.bank/'train', fit, a.device)
    val_data = stack_data(a.bank/'train', hold, a.device)
    assert train_data['rate'].shape == (583, 80) and val_data['rate'].shape == (64, 80)
    assert all(t.isfinite().all() for t in (*train_data.values(), *val_data.values()))
    if a.observations:
        pred = torch.load(a.observations,map_location=a.device,weights_only=True)
        assert pred['names']==fit+hold
        for group,segment in [(train_data,slice(0,len(fit))),(val_data,slice(len(fit),None))]:
            assert all(pred[k][segment].equal(group[k]) for k in ('ids','delta'))
            for k in ('rate','linear','gram'):
                assert group[k].shape==pred[k][segment].shape and pred[k].isfinite().all()
                group['est_'+k]=pred[k][segment]
    if a.continuations:
        assert a.init and not a.warm
        if a.observations and len(a.continuations)!=1:
            raise ValueError("Calibrated observation adaptation expects just one matching world")
        original,parts,extra = train_data,[],[]
        for path in a.continuations:
            info = json.loads((path/'config.json').read_text())
            assert info['names']==fit
            later = stack_data(path/'train',fit,a.device)
            assert all(v.isfinite().all() for v in later.values())
            assert int(later['previous_moves'].max())+max(a.horizons or [a.steps])<=32
            assert later['gt_area'].equal(original['gt_area'])
            parts.append(later)
            extra.append(info)
        # Clean training keeps measured observations for all states. No field
        # from the approximate planner is added unless --observations was set.
        train_data = {k:torch.cat([v]+[t[k] for t in parts]) for k,v in original.items()}
        offsets = [torch.zeros_like(parts[0]['offset'])]+[t['offset'] for t in parts]
        train_data.update(offset=torch.cat(offsets),
                          reference=original['initial'].repeat(len(offsets),1),
                          target=original['gt_initial'].repeat(len(offsets),1))
    actor = ResponseActor().to(a.device)
    if a.init:
        actor.load_state_dict(torch.load(a.init, map_location=a.device, weights_only=True))
    reward = Reward(a.gt_mix, a.rate_weight, a.reserve, a.bg_tolerance, a.bg_weight,
                    a.step_cost, a.fail_weight, a.linear_mix)
    a.out.mkdir(exist_ok=False)
    metadata = dict(args=vars(a), reward=asdict(reward), split_sha256=digest(a.split),
                    fit=fit, hold=hold, parameters=sum(p.numel() for p in actor.parameters()),
                    init_sha256=digest(a.init) if a.init else None,
                    observations_sha256=digest(a.observations) if a.observations else None,
                    continuation_config=(extra if a.continuations else None),
                    software=dict(torch=torch.__version__, cuda=torch.version.cuda),
                    device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'cpu',
                    source={Path(f).name:digest(f) for f in [__file__, *[sys.modules[x].__file__
                            for x in ('edit_world','response_policy','response_train')]]})
    (a.out/'config.json').write_text(json.dumps(metadata, indent=1, default=str))
    grid = [(d,a.saving) for d in sorted(set(a.direct))]
    val = {d:prepare(val_data,d,k) for d,k in grid}

    def assess(policy):
        return {str(d):evaluate_world(policy, *pair[:2], a.steps, a.prefix_reserve, pair[2])
                for d,pair in val.items()}

    with (a.out/'metrics.jsonl').open('x') as f:
        def report(row):
            row.update(seconds=round(time.monotonic()-start, 3))
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            prog = row.get('training', [])
            scores = {d:tuple(round(m[x],3) for x in ('gain','risk_adjusted','edits','bits'))
                      for d,m in row['hold'].items()}
            print(row['stage'], row['epoch'], row['seconds'], [round(v,4) for v in prog], scores,
                  flush=True)

        report(dict(stage='control', epoch=0, hold=assess(None)))
        report(dict(stage='init', epoch=0, hold=assess(actor)))
        for phase, rounds, lr, batch_size in [('bc',a.warm,a.warm_lr,a.warm_batch),
                                               ('grpo',a.epochs,a.lr,a.batch)]:
            if not rounds:
                continue
            opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=.01)
            best = -float('inf')
            for epoch in range(1,rounds+1):
                actor.train()
                logs = []
                indices = torch.randperm(len(train_data["ids"]),device=a.device)
                for batch in indices.split(batch_size):
                    d = rng.choice(a.direct)
                    batch_data = subset(train_data,batch)
                    obs, gt, measured = prepare(batch_data,d,a.saving)
                    if phase=='bc':
                        logs.append(imitate(actor, opt, obs, a.steps))
                    else:
                        origin = (Origin(*(batch_data[k] for k in Origin._fields))
                                  if a.continuations else None)
                        horizon = rng.choice(a.horizons) if a.horizons else a.steps
                        path = collect(actor, obs, gt, reward, horizon, a.group, measured, origin)
                        importance = origin.target if origin is not None else gt.initial
                        weights = (importance[:,0]/150).clamp(.1,6)**a.area_power
                        logs.append(update(actor, opt, path, passes=a.passes, clip=a.clip,
                                           discount=a.discount, weights=weights))
                        del path
                actor.eval()
                scores = assess(actor)
                metric = sum(m['risk_adjusted'] for m in scores.values()) / len(scores)
                path = a.out / f'{phase}_{epoch:03d}.pt'
                sha = save(actor,path)
                if metric > best:
                    best = metric
                    (a.out/(phase+'_best.pt')).write_bytes(path.read_bytes())
                report(dict(stage=phase, epoch=epoch, hold=scores, score=metric,
                            training=torch.stack(logs).mean(0).tolist(),
                            weights=path.name, sha256=sha, best=metric==best))
    print('completed', a.out, flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--split', default=Path('large/split.json'), type=Path)
    p.add_argument('--test', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--seed', type=int, default=1729)
    p.add_argument('--init', type=Path)
    p.add_argument('--observations',type=Path,help='Optional simulator predictions aligned to the measured action bank')
    p.add_argument('--direct', nargs='+', type=int, default=[16,32,64])
    p.add_argument('--saving', type=int, default=8)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--horizons',type=int,nargs='+',choices=range(1,33))
    p.add_argument('--continuations',type=Path,nargs='+',help='Additional noninitial states from the same fit images')
    p.add_argument('--linear-mix',type=float,default=0.)
    p.add_argument('--warm', type=int, default=12)
    p.add_argument('--warm-lr', type=float, default=.003)
    p.add_argument('--warm-batch', type=int, default=16)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=.0003)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--group', type=int, default=32)
    p.add_argument('--passes', type=int, default=2)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--discount', type=float, default=.9)
    p.add_argument('--area-power', type=float, default=.5,
                   help='Weight images by initial target SSE to this power, after normalization')
    p.add_argument('--gt-mix', type=float, default=.7)
    p.add_argument('--rate-weight', type=float, default=.025)
    p.add_argument('--reserve', type=float, default=3.)
    p.add_argument('--prefix-reserve', type=float, default=2.)
    p.add_argument('--bg-tolerance', type=float, default=.015)
    p.add_argument('--bg-weight', type=float, default=12.)
    p.add_argument('--step-cost', type=float, default=.004)
    p.add_argument('--fail-weight', type=float, default=1.)
    a = p.parse_args()
    if (min(a.warm, a.epochs)<0 or not a.warm+a.epochs or not 1<=a.steps<=32 or
        not 1<=min(a.direct)<=max(a.direct)<=64 or not 0<=a.saving<=16 or
        a.group<2 or min(a.batch,a.passes,a.warm_batch,a.lr,a.warm_lr)<=0 or
        not 0<a.clip<1 or not 0<=a.discount<=1 or min(a.prefix_reserve,a.area_power)<0):
        p.error('Invalid data, reward or training settings')
    return a


if __name__=='__main__':
    train(arguments())
