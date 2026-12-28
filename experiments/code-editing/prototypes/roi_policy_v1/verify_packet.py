"""Check 0..32 budgets on one real development image with a trained student."""
import argparse
import json
from pathlib import Path
import sys
import torch

from labels import groups, digest
from policy import Inputs, ROIPolicy, start, encode_one

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from base import DEVICE, Model, sha
from pack import Coder
from policy_data import train_images
from policy_metrics import check_frame
from search_student import ftic_state


@torch.no_grad()
def verify(a):
    model = Model('L')
    coder = Coder(model)
    policy = ROIPolicy().to(DEVICE).eval().requires_grad_(False)
    policy.load_state_dict(torch.load(a.weights, weights_only=True, map_location=DEVICE))
    name = groups()['val'][0]
    source = train_images().read([name])
    x, roi, _ = source
    calls = []
    hook = model.net.g_s.register_forward_pre_hook(lambda *args: calls.append(1))
    packets = []
    trials = []
    try:
        s, z = ftic_state(model, *source)
        base = coder.encode(s.q, z)
        inputs = Inputs(x, roi, s.y, s.q, s.mu, s.sigma)
        scene = policy.prepare(inputs)
        for cap in range(33):
            state = start(scene)
            q = inputs.q.contiguous().clone()
            actions = []
            for _ in range(cap):
                assert state.q.equal(q) and state.q0.equal(s.y.round())
                step = policy.step(scene, state, steps=cap)
                p, d = int(step.action.index[0]), int(step.action.delta[0])
                if p == -1:
                    assert d == 0 and step.state.stopped.all()
                    break
                assert abs(d) == 1 and p not in {m['index'] for m in actions}
                before = int(q.view(-1)[p])
                q.view(-1)[p] += d
                assert q.equal(step.state.q)
                actions.append(dict(index=p, channel=p//256, row=p//16%16, col=p%16,
                                    before=before, delta=d, after=before+d))
                state = step.state
                if state.stopped.all():
                    break
            packet, final = encode_one(policy, inputs, z, coder, steps=cap)
            trial = coder.encode(q, z)
            accepted = len(trial) <= len(base)
            assert final.equal(q if accepted else s.q)
            assert packet == (trial if accepted else base)
            assert cap or packet == base
            assert s.q.equal(s.y.round())
            packets.append((packet, final, trial, q))
            trials.append(dict(cap=cap, actions=actions, fallback=not accepted, size=len(packet),
                               trial_size=len(trial), sha=sha(packet), trial_sha=sha(trial)))
        assert not calls, 'Unexpected reconstruction before final packet selection'
    finally:
        hook.remove()
    for packet, final, trial, q in packets:
        check_frame(coder, packet, final, z)
        check_frame(coder, trial, q, z)
    if a.rows:
        decisions = [r for r in json.loads(a.rows.read_text())
                     if r['name'] == name and r['method'].startswith(a.tag+'_')]
        assert decisions
        for row in decisions:
            point = trials[int(row['method'].split('_')[-1])]
            assert point['sha'] == row['sha'] and point['trial_sha'] == row['trial_sha']
            assert row['action_list'] == [[m['index'],m['delta']] for m in point['actions']]
    data = dict(name=name, checkpoint=digest(a.weights), reference_size=len(base),
                reference_sha=sha(base), synthesis_calls_during_encoding=len(calls),
                checked_budgets=len(trials), checked_packets=2*len(packets), trials=trials)
    a.out.write_text(json.dumps(data, indent=1))
    print(name, 'budgets',len(trials),'checked',2*len(packets),'synthesis calls',len(calls))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--rows', type=Path)
    p.add_argument('--tag', default='BC')
    verify(p.parse_args())
