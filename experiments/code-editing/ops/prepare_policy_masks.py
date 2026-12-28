"""Recover only the matching training split from earlier local NUDT experiments."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np
from PIL import Image


def build(inputs, prior, split_file, out):
    names = (inputs / 'train.txt').read_text().splitlines()
    split = json.loads(split_file.read_text())
    assert len(names) == len(set(names)) == 663
    assert set(names) == set(split['train'] + split['val'])
    assert set(names).isdisjoint((inputs / 'test.txt').read_text().splitlines())
    preds = json.loads(zlib.decompress((inputs/'correction/train_predictions.z').read_bytes()))
    stage1 = prior / 'stage1_flic_per_dataset_20261207/inputs/NUDT_SIRST'
    stage2 = prior / 'stage2_flic_per_dataset_20261207/masks/NUDT_SIRST'
    extra = prior / 'reports/flic_detail_pretrain_20261218/long_c100_invdet/test_300/data'
    sources = [(stage1 / sub, stage2 / sub) for sub in ('train', 'val')]
    sources.append((extra/'image', extra/'mask'))
    counts = [0] * len(sources)
    manifest = []
    payloads = {}
    with zipfile.ZipFile(inputs / 'correction/train.zip') as images:
        assert sorted(images.namelist()) == sorted(names)
        for name in names:
            with Image.open(io.BytesIO(images.read(name))) as im:
                x = np.asarray(im.convert('RGB'))
            matches = [(i, src/name, mask/name) for i,(src,mask) in enumerate(sources)
                       if (src/name).is_file() and (mask/name).is_file()]
            if len(matches) != 1:
                raise ValueError(f'{name}: {len(matches)} matches')
            i, path, target = matches[0]
            with Image.open(path) as im:
                if not np.array_equal(x, np.asarray(im.convert('RGB'))):
                    raise ValueError(f'Input pixels differ for {name}')
            raw = target.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                mask = np.asarray(im.convert('L'))
            assert mask.shape == (256, 256) and set(np.unique(mask)) == {0,255}
            mask = mask > 0
            predicted = np.zeros_like(mask)
            predicted.flat[preds[name]] = True
            counts[i] += 1
            payloads[name] = raw
            manifest.append(dict(name=name, source=i, split='val' if name in split['val'] else 'train',
                pixels=int(mask.sum()), predicted=int(predicted.sum()),
                common=int((mask & predicted).sum()), union=int((mask | predicted).sum()),
                image_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                mask_sha256=hashlib.sha256(raw).hexdigest()))
    out.mkdir()
    with zipfile.ZipFile(out/'train_masks.zip', 'x') as dest:
        for name in names:
            dest.writestr(zipfile.ZipInfo(name),payloads[name])
    meta = dict(counts=counts, records=manifest,
        digest=hashlib.sha256((out/'train_masks.zip').read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(meta, indent=1))
    print('matched', counts, 'digest', meta['digest'])
    for sub in ['train', 'val']:
        rows = [r for r in manifest if r['split']==sub]
        print(sub, len(rows), 'target pixels', sum(r['pixels'] for r in rows),
              'mask IoU', sum(r['common'] for r in rows)/sum(r['union'] for r in rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=Path('inputs'))
    p.add_argument('--prior', type=Path, required=True)
    p.add_argument('--split', type=Path, default=Path('large/split.json'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    build(args.inputs, args.prior, args.split, args.out)
