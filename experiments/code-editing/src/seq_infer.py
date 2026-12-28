"""Run an existing policy on FTIC input names with a configurable step budget."""
import argparse
import json
from pathlib import Path

import torch
from base import DEVICE, HERE, Images, Model
from pack import Coder
from seq_reinforce import MAX_STEPS, prepare, rollout
from search_student import SearchStudent


@torch.no_grad()
def infer(student, net, h, state, steps, fixed_steps=False):
    if type(steps) is not int or not 0 <= steps <= MAX_STEPS:
        raise ValueError("steps must be an integer from 0 to 32")
    if not steps:
        return state.q
    return rollout(student, net, h, state, steps=steps, fixed_steps=fixed_steps)[-1]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--steps', type=int, choices=range(MAX_STEPS+1), required=True)
    p.add_argument('--fixed-steps', action='store_true', help='Ignore voluntary STOP only')
    p.add_argument('--name', required=True, help='Image name from inputs/test.txt')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.name not in (HERE/'inputs/test.txt').read_text().splitlines():
        p.error('Unknown input name')
    model = Model('L')
    student = SearchStudent().to(DEVICE).eval()
    student.load_state_dict(torch.load(a.weights, weights_only=True, map_location=DEVICE))
    s,r,h = prepare(model, Images(), a.name)
    q = infer(student, model.net, h, s, a.steps, a.fixed_steps)
    packet = Coder(model).encode(q,r)
    with a.out.open('xb') as f:
        f.write(packet)
    print(json.dumps(dict(requested=a.steps, actual=int((q!=s.q).sum()),
                          fixed=a.fixed_steps, size=len(packet))))


if __name__=='__main__':
    main()
