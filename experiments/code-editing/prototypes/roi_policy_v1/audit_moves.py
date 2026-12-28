"""Offline schema check on the old G32 development paths. No learning.

Supply the historical path_G32/path.csv and detector predictions. The latter
can be a compressed train_predictions.z or one JSON array per PNG stem.
No FTIC checkpoint, ground-truth mask, raw image or reconstruction is loaded.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zlib
from collections import Counter, defaultdict

import torch

from policy import CHANNELS, CELLS, MAX_EDITS, Inputs, Move, ROIPolicy, start


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@torch.inference_mode()
def audit(paths: Path, masks: Path, reference: Path):
    torch.set_num_threads(2)
    torch.manual_seed(1729)
    with reference.open(encoding='utf-8-sig') as f:
        ref = {r['name']: r for r in csv.DictReader(f) if r['method']=='gxfer'}
    require(len(ref)==80, 'Expected 80 G32 development files')
    paths_by_name = defaultdict(list)
    with paths.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            require(row['method']=='gxfer', 'Unexpected trace method')
            paths_by_name[row['name']].append(row)
    require(set(ref)==set(paths_by_name), 'Unexpected image split')
    names = list(ref)
    predictions = None if masks.is_dir() else json.loads(zlib.decompress(masks.read_bytes()))
    roi = torch.zeros(len(names), 1, 256, 256)
    traces = []
    for i, name in enumerate(names):
        pixels = (json.loads((masks / (Path(name).stem+'.json')).read_text())
                  if predictions is None else predictions[name])
        require(len(pixels)==int(ref[name]['predicted']) and len(pixels)==len(set(pixels))
                and all(0 <= v < 65536 for v in pixels), 'Bad predicted support')
        roi[i].view(-1)[pixels] = 1
        full = paths_by_name[name]
        n = int(ref[name]['edits'])
        require(0 < n <= MAX_EDITS and len(full)>n, 'Invalid path length')
        require(full[n]['sha256']==ref[name]['sha'] and full[n]['selected']=='True',
                'Refusing an uncommitted or mismatched prefix')
        require(all(int(row['step'])==j and int(row['sent'])==n
                    for j,row in enumerate(full)), 'Invalid step sequence')
        traces.append(full[1:n+1])

    # The assertions below only test encoding of the actions and state transitions.
    # Supply placeholders for unavailable encoder features. No scores are evaluated
    # against rewards or used to select a policy.
    q = torch.zeros(len(names), CHANNELS, 16, 16)
    inp = Inputs(torch.zeros_like(roi), roi, q, q, q, torch.ones_like(q))
    policy = ROIPolicy().eval()
    scene = policy.prepare(inp)
    state = start(scene)
    expected = torch.zeros_like(q)
    groups, outside_files = Counter(), set()
    for step in range(max(map(len, traces))):
        labels, signs = [], []
        for i, trace in enumerate(traces):
            if step>=len(trace):
                labels.append(-1)
                signs.append(0)
                continue
            row = trace[step]
            idx, sign = int(row['position']), int(row['delta'])
            channel, y, x = (int(row[k]) for k in ('channel','y','x'))
            require(0<=channel<CHANNELS and 0<=x<16 and 0<=y<16, 'Out of range')
            require(idx==channel*CELLS+y*16+x and sign in (-1,1), 'Bad position or sign')
            require(expected[i,channel,y,x]==0, 'Duplicate edit')
            expected[i,channel,y,x] = sign
            local = bool(scene.local[i,idx%CELLS])
            source = 'saving' if row['saving']=='True' else 'quality'
            groups[('local_' if local else 'outside_') + source] += 1
            if not local:
                outside_files.add(names[i])
            labels.append(idx)
            signs.append(sign)
        t = Move(torch.tensor(labels),torch.tensor(signs))
        result = policy.step(scene, state, forced=t)
        require(result.log_prob.isfinite().all(), 'Action had no support')
        require(result.action.delta.equal(t.delta) and result.action.index.equal(t.index),
                'Action did not round trip')
        state = result.state
        require(state.edits.equal(expected), 'State disagrees with explicit replay')
    require(state.stopped.all(), 'Paths must be stopped or at budget')
    return dict(scope='G32 / gxfer / development only', images=len(names),
                committed_edits=sum(map(len,traces)), outside_files=len(outside_files),
                max_edits=max(map(len,traces)), by_region_and_source=dict(groups),
                parameters=sum(p.numel() for p in policy.parameters()),
                path_sha256=sha256(paths), reference_sha256=sha256(reference),
                roi_u8_sha256=hashlib.sha256(roi.byte().numpy().tobytes()).hexdigest(),
                synthetic_encoder_features=True, optimizer_steps=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('paths','masks','reference'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))
