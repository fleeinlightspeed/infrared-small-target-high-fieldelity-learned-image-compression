"""Masked training inputs for latent policies. Annotations are kept separate from the encoder."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np
from PIL import Image
import torch

from base import DEVICE, HERE, Images


def partitions():
    split = json.loads(Path('large/split.json').read_text())
    test = (HERE/'inputs/test.txt').read_text().splitlines()
    names = split['train'] + split['val'] + test
    assert len(split['train']) == 647 and len(split['val']) == 16 and len(test) == 664
    assert len(set(names)) == len(names)
    return {**split, 'test': test}


def train_images():
    db = Images()
    db.zip.close()
    db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
    db.cores = json.loads(zlib.decompress((HERE/'inputs/correction/train_predictions.z').read_bytes()))
    return db


def train_labels(folder):
    archive = Path(folder)/'train_masks.zip'
    manifest = json.loads((archive.parent / 'manifest.json').read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['digest']
    masks = zipfile.ZipFile(archive)
    split = partitions()
    assert sorted(masks.namelist()) == sorted(split['train'] + split['val'])
    return masks


def label(archive, name):
    with Image.open(io.BytesIO(archive.read(name))) as im:
        mask = np.asarray(im.convert('L')) > 0
    assert mask.shape == (256, 256)
    return torch.tensor(mask, device=DEVICE)[None, None]
