"""Profile contrast errors perpendicular to the predicted box on frozen outputs.

No detector, policy or candidate generation runs in this experiment. Directions
are normalized from inside to outside. Only the decoder uses the GPU.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import numpy as np


METHODS = ['L', 'S24', 'R2', 'R4']


def crossings(box, radius):
    """Flat indices for each single-crossing segment of length 2*(radius+1)."""
    assert radius >= 0 and box.dtype == bool and box.ndim == 2
    offsets = np.arange(-radius, radius + 2)
    segments = []
    for plane, indices in ((box, np.arange(box.size).reshape(box.shape)),
                           (box.T, np.arange(box.size).reshape(box.shape).T)):
        rows, first = np.nonzero(np.diff(plane, axis=1))
        forward = plane[rows, first]
        origin = first + (~forward)
        cols = origin[:, None] + np.where(forward, 1, -1)[:, None]*offsets
        valid = ((cols >= 0) & (cols < plane.shape[1])).all(axis=1)
        rows, cols = rows[valid, None], cols[valid]
        keep = (plane[rows, cols] == (offsets <= 0)).all(axis=1)
        segments.append(indices[rows, cols][keep])
    return np.concatenate(segments)


def measure(err, segments):
    out = {}
    for k, sites in segments.items():
        adjacent = np.abs(np.diff(err.ravel()[sites], axis=1))
        out[k] = dict(n=len(sites), absolute=adjacent.sum(axis=0).tolist())
    return out


def load(p):
    return json.loads(p.read_text())


def run(a):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
    import torch
    from base import Images, Model, sha, HERE, DEVICE
    from pack import Coder
    from policy_data import label, partitions
    from search import luma

    order = partitions()['test']
    cfg = load(a.run/'config.json')
    assert cfg['config_sha256'] == a.lock and not cfg['shared']
    assert cfg['names'] == order and cfg['dy'] == 1 and cfg['split'] == 'test'
    table = {(r['name'], r['method']): r for r in load(a.run/'rows.json') if r['method'] in METHODS}
    assert len(table) == len(METHODS)*len(order)
    scripts = [Path(__file__), HERE/'src/model_id.py'] + [
        Path(sys.modules[k].__file__) for k in ('base', 'pack', 'search', 'policy_data')]
    meta = dict(config=a.lock, names=order, methods=METHODS, device=DEVICE,
                torch=str(torch.__version__), rows=sha((a.run/'rows.json').read_bytes()),
                source={p.name: sha(p.read_bytes()) for p in scripts})
    a.out.mkdir(exist_ok=True)
    identity = a.out/'info.json'
    if identity.exists():
        assert load(identity) == meta
    else:
        identity.write_text(json.dumps(meta, indent=1))
    db = Images()
    codec = Coder(Model('L'))
    start = time.monotonic()
    with torch.no_grad(), zipfile.ZipFile(HERE/'inputs/gt.zip') as masks:
        for i, name in enumerate(order):
            stem = Path(name).stem
            dest = a.out/(stem+'.json')
            if not dest.exists():
                x, _, b = db.read([name])
                gt = label(masks, name)[0, 0].bool().cpu().numpy()
                box = b[0, 0].bool().cpu().numpy()
                segments = {}
                for radius in (0, 1, 3):
                    sites = crossings(box, radius)
                    segments[f'all{radius}'] = sites
                    segments[f'bg{radius}'] = sites[~gt.ravel()[sites].any(axis=1)]
                count = sum(int(np.diff(box, axis=k).sum()) for k in (0, 1))
                assert len(segments['all0']) == count
                cache, rows = {}, []
                raw = luma(x)[0].double().cpu().numpy()
                for method in METHODS:
                    ref = table[name, method]
                    packet = (a.run/'frames'/(stem+'_'+method+'.flx')).read_bytes()
                    digest = sha(packet)
                    assert digest == ref['sha'] and len(packet) == ref['size']
                    if digest not in cache:
                        _, _, decoded, dy, idx = codec.decode(packet)
                        assert (dy, idx) == (1., 0)
                        gray = luma(decoded)[0].contiguous().cpu().numpy()
                        assert sha(gray.tobytes()) == ref['luma_sha']
                        err = gray.astype(np.float64) - raw
                        assert math.isclose(float((err[gt]**2).sum()), ref['sse'], rel_tol=1.e-9)
                        assert math.isclose(float((err[~gt]**2).sum()), ref['bg'], rel_tol=1.e-9)
                        cache[digest] = measure(err, segments)
                    rows.append(dict(name=name, method=method, sha=digest, luma_sha=ref['luma_sha'],
                                     profile=cache[digest]))
                tmp = dest.with_suffix('.part')
                tmp.write_text(json.dumps(rows, allow_nan=False))
                tmp.replace(dest)
            rows = load(dest)
            assert [r['method'] for r in rows] == METHODS
            assert all(r['name'] == name and r['sha'] == table[name, r['method']]['sha'] for r in rows)
            if (i+1) % 32 == 0 or i in (0, len(order)-1):
                print(i+1, len(order), name, round(time.monotonic()-start, 1), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('dynamic-1227/test/test'))
    p.add_argument('--lock', required=True)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
