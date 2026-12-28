"""Native 512 input adapters. Policies receive only RGB and fixed NUDT MSHNet hints."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import base
from base import DEVICE, HERE, sha
from live_response import SOURCE, WEIGHT, load_msh


EXPECTED = {
    'test.txt':'5b9c1b2d14dbbc50637b1a5b8de7168f103635a613b2d271e73630bba04e1d46',
    'train.txt':'7e63016926e5e0144cb0e73a72e3ca50472fa2aeff315511b3e929ef4c82b264',
    'hints.json':'eddd2db0ce2b6e8cfeb4cbaee8ad4ebd7c5fb4ee9e779942a244636cd9c9a45d',
    'raw.zip':'7ec90f98fe01f41abb8e429739f74026fe1b73af8c58a68b446c246804f532e7',
    'gt.zip':'3b645353ca95fa16584e89ff23977754e6fe56947394ad79a2b78646954c5c90'}


def expand(s):
    center = (s.start+s.stop)*.5
    radius = max(8,.75*(s.stop-s.start))
    return slice(max(0,int(np.floor(center-radius))),min(512,int(np.ceil(center+radius))))


def mask(indices):
    core = np.zeros((512,512),dtype=np.float32)
    core.flat[indices] = 1
    box = np.zeros_like(core)
    objects = find_objects(label(core,np.ones((3,3)))[0])
    for i,j in objects:
        box[expand(i),expand(j)] = 1
    return torch.from_numpy(core)[None,None],torch.from_numpy(box)[None,None],len(objects)


def tensor(raw):
    with Image.open(io.BytesIO(raw)) as im:
        assert im.size==(512,512) and im.mode in ('L','RGB')
        return torch.from_numpy(np.array(im.convert('RGB'))).permute(2,0,1).contiguous()[None].float()/255.


class ExternalImages:
    def __init__(self,path):
        self.raw = zipfile.ZipFile(path/'raw.zip')
        self.hints = json.loads((path/'hints.json').read_text())
        self.record = json.loads((path/'integrity.json').read_text())['files']

    def read(self,names):
        name, = names
        data = self.raw.read(name)
        assert sha(data)==self.record[name]['raw']
        pred = self.hints[name]
        core,box,k = mask(pred['indices'])
        assert pred['objects']==k and pred['box']==int(box.sum())
        return tuple(t.to(DEVICE) for t in (tensor(data),core,box))


def external_inputs(folder,split):
    if split in ('IRSTD-1K','native2'):
        path = HERE/'inputs/native'
        expected = EXPECTED
        list_path = 'test.txt' if split=='IRSTD-1K' else 'train.txt'
        origin = 'BasicIRSTD IRSTD-1K, original published test' if split=='IRSTD-1K' else 'train smoke'
    else:
        assert split=='SIRST'
        path,list_path = folder/'SIRST','val.txt'
        data = json.loads((path/'integrity.json').read_text())
        assert data['detector']==WEIGHT and data['network']==SOURCE
        expected = data['packs']
        origin = 'SIRST project validation, seed 42'
    assert all(sha((path/k).read_bytes())==v for k,v in expected.items())
    names = (path/list_path).read_text().splitlines()
    assert len(names)==len(set(names))=={'native2':2,'IRSTD-1K':201,'SIRST':34}[split]
    assert all(Path(name).name==name and name.endswith('.png') for name in names)
    images,gt = ExternalImages(path),zipfile.ZipFile(path/'gt.zip')
    assert set(names)<=set(images.hints) and set(names)<=set(gt.namelist())
    return images,gt,names,dict(inputs=expected,origin=origin,detector=WEIGHT,network=SOURCE,
                                loader=sha(Path(__file__).read_bytes()),size=512)


def external_label(archive,name):
    with Image.open(io.BytesIO(archive.read(name))) as im:
        gt = np.asarray(im.convert('L'))>0
    assert gt.shape==(512,512)
    return torch.tensor(gt,device=DEVICE)[None,None]


@torch.no_grad()
def predict(model,data):
    mu = torch.tensor([.485,.456,.406])[None,:,None,None]
    sd = torch.tensor([.229,.224,.225])[None,:,None,None]
    logits = model((tensor(data)-mu)/sd,True)[1]
    assert logits.isfinite().all()
    scores = F.interpolate(logits,(512,512),mode='bilinear',align_corners=False).sigmoid()
    indices = np.flatnonzero((scores[0,0]>.5).numpy()).tolist()
    core,box,count = mask(indices)
    return dict(indices=indices,objects=count,box=int(box.sum()))


def prepare(a):
    model = load_msh(a.cache,base,base.torch_data)
    native = HERE/'inputs/native'
    existing = ExternalImages(native)
    # Cross-check the cached NUDT detector on the external train images.
    for name in (native/'train.txt').read_text().splitlines():
        assert predict(model,existing.raw.read(name))==existing.hints[name]
    print('Native train hints match',flush=True)
    s1 = a.root/'stage1_flic_per_dataset_20261207'
    s2 = a.root/'stage2_flic6_per_dataset_20261207'
    f = s1/'splits.json'
    info = json.loads(f.read_text())
    names = sorted(info['datasets']['SIRST']['val'])
    assert info['seed']==42 and len(set(names))==len(names)==34
    assert not set(names).intersection(info['datasets']['SIRST']['train'])
    images,masks = s1/'inputs/SIRST/val',s2/'masks/SIRST/val'
    assert names==sorted(p.name for p in images.glob('*.png'))==sorted(p.name for p in masks.glob('*.png'))
    dest = a.out/'SIRST'
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'val.txt').write_text(''.join(n+'\n' for n in names))
    hints,record = {},{}
    with zipfile.ZipFile(dest/'raw.zip','x') as out:
        for name in names:
            raw = (images/name).read_bytes()
            hints[name] = predict(model,raw)
            out.writestr(zipfile.ZipInfo(name,(2026,12,27,0,0,0)),raw)
            record[name] = dict(raw=sha(raw))
    (dest/'hints.json').write_text(json.dumps(hints,separators=(',',':')))
    with zipfile.ZipFile(dest/'gt.zip','x') as out:
        for name in names:
            data = (masks/name).read_bytes()
            out.writestr(zipfile.ZipInfo(name,(2026,12,27,0,0,0)),data)
            record[name]['gt'] = sha(data)
    keys = ('val.txt','raw.zip','gt.zip','hints.json')
    result = dict(files=record,packs={k:sha((dest/k).read_bytes()) for k in keys},detector=WEIGHT,
                  network=SOURCE,split=sha(f.read_bytes()),loader=sha(Path(__file__).read_bytes()))
    (dest/'integrity.json').write_text(json.dumps(result,indent=1))
    print('Prepared SIRST',len(names),'empty predictions',sum(not h['indices'] for h in hints.values()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    prepare(p.parse_args())
