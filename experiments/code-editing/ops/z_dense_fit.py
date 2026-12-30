"""One fixed fit using Z scores for all edit-vs-NO_OP margins and the best class."""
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


def objectives(logits, valid, labels, signed_gains):
    """Keep the hard target. Teach relative utility even for non-winning moves."""
    ce = F.cross_entropy(logits, labels)
    margin = logits[:, 1:] - logits[:, :1]
    # Mask before loss computation to prevent -inf or NaN from invalid actions.
    errors = F.smooth_l1_loss(margin.masked_fill(~valid, 0),
                              torch.asinh(signed_gains.masked_fill(~valid, 0)),
                              beta=1., reduction='none')
    return ce, (errors.sum(1) / valid.sum(1).clamp_min(1)).mean()


def verified_data(results):
    old = results / 'z-pilot/result'
    aligned = results / 'z-align'
    align.preflight(old, aligned / 'values')
    # The old scorer, installed actor, baseline decisions and score files are immutable.
    pinned = {
        Path(align.__file__): '58cd9a02fb40bf79f2e4a5bafadc0f129eb49bbaca69ff50748a1ad708e5eccf',
        Path(__file__).resolve().parents[1] / 'src/response_policy.py':
            '46c71d044359818659eef5eb6c96d639ae4af3837c2e6012f2255113e2bb8d96',
        aligned / 'fit/student.pt': 'c75bc4806d062279269b55e6a18afbde6bd7c404e38da232d1ac3e3bfec8ca59',
        aligned / 'fit/states.csv': '780670964a2e44b0225244cdd4aad96ee80c41d9e39cc90b688f8cebf49e2539',
        aligned / 'fit/values_sha.json': '743f444306b363bd7a671824cdbcc8dab5c27b784b25ab43e3024445e1ec55a2',
        aligned / 'fit/fit.json': '2d5798b68eda65f291aef975e7fedafd7b72ec961267f4bd20062be8f38d83fb',
    }
    for path, sha in pinned.items():
        assert align.digest(path) == sha, path
    hashes = json.loads((aligned / 'fit/values_sha.json').read_text())
    assert len(hashes) == 16
    for name, sha in hashes.items():
        assert align.digest(aligned / 'values' / name) == sha
    kept, refs = align.data_for(old, aligned / 'values', True)
    x = torch.stack([r['x'] for r in kept])
    mask = torch.stack([r['valid'] for r in kept])
    y = torch.tensor([pilot.mapped(r) for r in kept])
    g = torch.stack([r['last'] - truth[:, 0].double()
                     for _, _, _, r, _, truth, _, _ in refs]).float()
    assert x.shape == (223, 144, 28) and mask.all() and torch.isfinite(x).all()
    assert g.shape == mask.shape and torch.isfinite(g).all()
    assert torch.equal(y, g.argmax(dim=1) + 1) and (g.amax(1) > align.EPS).all()
    assert int((g > align.EPS).sum()) == 7843 and int((g < -align.EPS).sum()) == 24269
    assert all(fold == 'fit' for _, fold, *_ in refs)
    return (x, mask, y, g), refs


def setup():
    assert __debug__ and pilot.SEED == 122843 and pilot.EPOCHS == 40
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def inputs_hash(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(data, out):
    x, mask, labels, gains = data
    torch.manual_seed(pilot.SEED)
    net = pilot.ResponseActor()
    assert sum(p.numel() for p in net.parameters()) == 8498
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    order = hashlib.sha256()
    history = []
    updates = 0
    for epoch in range(1, pilot.EPOCHS + 1):
        ce_total = aux_total = 0.
        permutation = torch.randperm(len(labels))
        order.update(permutation.numpy().tobytes())
        for b in permutation.split(32):
            logits = net(x[b], mask[b])
            ce, aux = objectives(logits, mask[b], labels[b], gains[b])
            loss = ce + aux
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            ce_total += ce.detach().item() * len(b)
            aux_total += aux.detach().item() * len(b)
            updates += 1
        record = dict(epoch=epoch, updates=updates, ce=ce_total / len(labels),
                      margin=aux_total / len(labels), total=(ce_total + aux_total) / len(labels))
        history.append(record)
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps(record), flush=True)
    assert updates == 280
    torch.save(net.eval().state_dict(), out / 'student.pt')
    log = dict(seed=pilot.SEED, epochs=pilot.EPOCHS, updates=updates, parameters=8498,
               kept=len(labels), candidate_count=int(mask.sum()), no_op=int((labels == 0).sum()),
               positive=int((gains > align.EPS).sum()), negative=int((gains < -align.EPS).sum()),
               batches_sha256=order.hexdigest(), history=history,
               weights_sha256=align.digest(out / 'student.pt'))
    (out / 'fit.json').write_text(json.dumps(log, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--check', action='store_true', help='Check training inputs without fitting.')
    args = parser.parse_args()
    setup()
    root = args.results / 'z-dense'
    dataset, _ = verified_data(args.results)
    meta = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                threads=torch.get_num_threads(), device='cpu', seed=pilot.SEED,
                inputs_sha256=inputs_hash(dataset), protocol_sha256=align.digest(root / 'PROTOCOL.md'),
                code_sha256={s: align.digest(Path(__file__).with_name(s)) for s in [
                    'z_dense_fit.py', 'z_dense_eval.py', 'z_align_eval.py', 'z_pilot_eval.py']})
    print(json.dumps(meta, indent=2), flush=True)
    if args.check:
        return
    out = root / 'fit'
    out.mkdir(exist_ok=False)
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    fit(dataset, out)
    print('PASS 223 fixed training states, 32112 candidate margins, 280 updates', flush=True)


if __name__ == '__main__':
    main()
