"""Score complete FLX1 frames after all policy decisions are fixed."""
import math

import numpy as np
from scipy.ndimage import find_objects, label
import torch

from base import now, sha
from search import luma


@torch.no_grad()
def check_frame(coder, frame, q, z, timings=None):
    if frame[:4] != b'FLX1':
        raise ValueError('Expected an unmodified FTIC-L stream')
    start = now()
    decoded, hyper, rec, dy, idx = coder.decode(frame)
    end = now()
    assert dy == 1. and idx == 0 and decoded.equal(q) and hyper.equal(z)
    assert (coder.m.run(q, z)[0] - rec).abs().max().item() < 2e-4
    if timings is not None:
        timings.update(decode_seconds=end-start, verify_seconds=now()-end)
    return rec


def score(name, method, image, core, gt, frame, rec, edits):
    err = (luma(image)[0].double()-luma(rec)[0].double()).square().cpu().numpy()
    assert np.isfinite(err).all()
    gt = gt[0,0].bool().cpu().numpy()
    core = core[0,0].bool().cpu().numpy()
    components, n = label(gt, np.ones((3,3)))
    objects = []
    for j, sl in enumerate(find_objects(components), 1):
        inside = components[sl] == j
        objects.append(dict(id=j, area=int(inside.sum()),
                            sse=float(err[sl][inside].sum()),
                            missed=not bool(core[sl][inside].any())))
    assert n == len(objects)
    return dict(name=name, method=method, size=len(frame), sha=sha(frame), edits=edits,
                luma_sha=sha(luma(rec)[0].contiguous().cpu().numpy().tobytes()),
                target=int(gt.sum()), sse=float(err[gt].sum()), bg=float(err[~gt].sum()),
                predicted=int(core.sum()), pred_sse=float(err[core].sum()), objects=objects)


def aggregate(rows):
    def total(key):
        return sum(row[key] for row in rows)
    def psnr(sse, n):
        return 10 * math.log10(255**2 * n / sse) if n and sse > 0 else None
    pixels = 65536 * len(rows)
    targets = total('target')
    objects = [obj for row in rows for obj in row['objects']]
    data = dict(images=len(rows), bytes=total('size'), bpp=8 * total('size') / pixels,
                target_pixels=targets, target=psnr(total('sse'), targets),
                predicted=psnr(total('pred_sse'), total('predicted')),
                bg=psnr(total('bg'), pixels-targets), full=psnr(total('sse')+total('bg'),pixels),
                edits=total('edits')/len(rows))
    for key, group in [('instance',objects), ('small',[o for o in objects if o['area'] <= 16]),
                       ('miss',[o for o in objects if o['missed']])]:
        data[key+'_n'] = len(group)
        data[key] = psnr(sum(o['sse']/o['area'] for o in group),len(group))
    return data
