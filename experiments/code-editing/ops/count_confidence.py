"""Verify the fitted 2 x 4 x 4 lookup table from initial FTIC-L residuals."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import convolve
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from target_confidence import COUNTS, frequencies


def main(a):
    split = json.loads(a.split.read_text())
    fit = split['train'][:583]
    test = a.test.read_text().splitlines()
    assert len(set(fit))==583 and not set(fit)&set(test+split['val']+split['train'][583:])
    size = np.zeros((2,4,4,2),dtype=np.int64)
    energy = np.zeros_like(size,dtype=np.float64)
    with zipfile.ZipFile(a.masks/'train_masks.zip') as masks:
        for name in fit:
            with Image.open(io.BytesIO(masks.read(name))) as im:
                gt = (np.array(im)>0).astype(np.int32)
            state = torch.load(a.context/(Path(name).stem+'.pt'),weights_only=True,map_location='cpu')
            pixel = state['pixel'].numpy()
            core = np.zeros_like(gt)
            core.flat[pixel] = state['mask'][0].numpy()
            count = convolve(core,np.ones((3,3),np.int32),mode='constant').ravel()[pixel]
            valid = count>0
            assert np.array_equal(valid,state['mask'][1].numpy().astype(bool))
            group = np.digitize(count,[4,6,8])
            error = state['error'].numpy().astype(np.float64)
            band = np.digitize(np.abs(error),[2,4,8])
            index = tuple(v[valid] for v in (core.ravel()[pixel],group,band,gt.ravel()[pixel]))
            np.add.at(size,index,1)
            np.add.at(energy,index,error[valid]**2)
    assert size.tolist()==COUNTS
    data = dict(images=len(fit),split_sha256=hashlib.sha256(a.split.read_bytes()).hexdigest(),
                axes=['core','neighbors_1_4_6_8','residual_0_2_4_8','gt'],
                counts=COUNTS,energy=energy.tolist(),probabilities=frequencies(torch.Tensor(COUNTS)).tolist())
    a.out.mkdir(exist_ok=False)
    (a.out/'counts.json').write_text(json.dumps(data,indent=1))
    print(len(fit),'training names and all 32 frequencies verified')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--test',type=Path,default=Path('inputs/test.txt'))
    main(p.parse_args())
