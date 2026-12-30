"""A single online hard-negative experiment on the frozen Z teacher states."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import z_align_eval as align
import z_pilot_eval as pilot
import z_dense_fit as dense


def objectives(logits, valid, labels, gains):
    """Each row has a beneficial teacher target and at least one harmful candidate."""
    if not (valid & (gains < -align.EPS)).any(1).all() or (labels <= 0).any():
        raise ValueError('Need both a harmful edit and a positive best move in each row')
    target = gains.masked_fill(~valid, 0.).asinh()
    d = logits[:, 1:] - logits[:, :1]
    errors = d - target
    violations = errors.masked_fill(~(valid & (gains < -align.EPS)), -torch.inf)
    worst, index = violations.max(dim=1)
    positive = -errors.gather(1, (labels - 1).unsqueeze(1)).squeeze(1)
    gaps = torch.stack((positive, worst), dim=1).relu()
    rank = F.smooth_l1_loss(gaps, torch.zeros_like(gaps), beta=1.)
    return F.cross_entropy(logits, labels), rank, index + 1, gaps


def preparation(root):
    dense.setup()
    check = root/'z-dense/fit'
    assert align.digest(check/'run.json') == '3f1cd834353ecf2c9600e375567c6c7f888d7b12a2046a8b8d7124c1e5cf1966'
    assert align.digest(check/'fit.json') == '3ae227683d4f538fa73d75bf16b03e8735bc6ec30c8efd323b0a47879b59fa28'
    prior = json.loads((check/'run.json').read_text())
    for name, sha in prior['code_sha256'].items():
        assert align.digest(Path(__file__).with_name(name)) == sha
    tensors, refs = dense.verified_data(root)
    x, valid, labels, g = tensors
    assert (g < -align.EPS).any(1).all()
    assert (g.gather(1, labels[:, None]-1) > align.EPS).all()
    assert set(k[1] for k in refs) == {'fit'} and len({k[0] for k in refs}) == 16
    assert dense.inputs_hash(tensors) == prior['inputs_sha256']
    assert str(torch.__version__) == prior['torch'] and np.__version__ == prior['numpy']
    meta = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                threads=torch.get_num_threads(), seed=pilot.SEED, device='cpu',
                inputs_sha256=dense.inputs_hash(tensors),
                protocol_sha256=align.digest(root/'z-hard/PROTOCOL.md'),
                batches_sha256=json.loads((check/'fit.json').read_text())['batches_sha256'],
                code_sha256={name: align.digest(Path(__file__).with_name(name))
                             for name in ['z_hard_fit.py', 'z_hard_eval.py', *prior['code_sha256']]})
    return tensors, refs, meta


def train(tensors, folder, meta):
    x, valid, labels, g = tensors
    n = len(labels)
    torch.manual_seed(pilot.SEED)
    net = pilot.ResponseActor()
    assert sum(p.numel() for p in net.parameters()) == 8498
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    order = hashlib.sha256()
    # Pre-update logits allow a separate exact mining audit without a second fit.
    scores = torch.empty((pilot.EPOCHS, n, valid.shape[1]+1))
    mined = torch.zeros((pilot.EPOCHS, n), dtype=torch.long)
    history = []
    updates = 0
    for e in range(pilot.EPOCHS):
        ce_total = rank_total = 0.
        active = torch.zeros(2, dtype=torch.long)
        permutation = torch.randperm(n)
        order.update(permutation.numpy().tobytes())
        for b in permutation.split(32):
            logits = net(x[b], valid[b])
            ce, rank, neg, gaps = objectives(logits, valid[b], labels[b], g[b])
            loss = ce + rank
            assert torch.isfinite(loss)
            scores[e,b] = logits.detach()
            mined[e,b] = neg.detach()
            active += (gaps.detach() > 0).sum(0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            ce_total += ce.detach().item()*len(b)
            rank_total += rank.detach().item()*len(b)
            updates += 1
        record = dict(epoch=e+1, updates=updates, ce=ce_total/n, rank=rank_total/n,
                      total=(ce_total+rank_total)/n, active_positive=int(active[0]),
                      active_negative=int(active[1]))
        history.append(record)
        if not e or (e+1) % 10 == 0:
            print(json.dumps(record), flush=True)
    assert updates == 280 and order.hexdigest() == meta['batches_sha256']
    assert (mined > 0).all() and torch.isfinite(scores).all()
    assert (g[None].expand(pilot.EPOCHS,-1,-1).gather(2, mined[:,:,None]-1) < -align.EPS).all()
    torch.save(net.eval().state_dict(), folder/'student.pt')
    torch.save(dict(scores=scores, chosen=mined), folder/'mining.pt')
    log = dict(seed=pilot.SEED, epochs=pilot.EPOCHS, updates=updates, parameters=8498, kept=n,
               positive=int((g>align.EPS).sum()), negative=int((g < -align.EPS).sum()),
               batches_sha256=order.hexdigest(), history=history,
               weights_sha256=align.digest(folder/'student.pt'), mining_sha256=align.digest(folder/'mining.pt'))
    (folder/'fit.json').write_text(json.dumps(log, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    tensors, _, meta = preparation(args.results)
    print(json.dumps(meta, indent=2), flush=True)
    if args.check:
        return
    folder = args.results/'z-hard/fit'
    folder.mkdir(exist_ok=False)
    (folder/'run.json').write_text(json.dumps(meta, indent=2)+'\n')
    train(tensors, folder, meta)
    print('PASS one fit, 280 matched updates, 8920 hard negative selections')


if __name__ == '__main__':
    main()
