"""Post-encoding overlap of the cached detector support and reference masks.

CPU only. No frame selection, model loading or access to any input image.
Exports scalar counts and consistency digests, never pixel arrays.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def counts(indices,raw,side):
    gt=np.asarray(Image.open(io.BytesIO(raw)).convert('L'))>0
    assert gt.shape==(side,side)
    pred=np.zeros_like(gt)
    assert len(indices)==len(set(indices))
    assert all(0<=i<gt.size for i in indices)
    pred.flat[indices]=True
    labels,total=label(gt,np.ones((3,3)))
    parts=[]
    for i,sl in enumerate(find_objects(labels),1):
        inside=labels[sl]==i
        parts.append((i,int(inside.sum()),not bool(np.logical_and(inside,pred[sl]).any())))
    assert len(parts)==total
    info=dict(target=int(gt.sum()),predicted=int(pred.sum()),intersection=int((gt&pred).sum()),
              union=int((gt|pred).sum()),instances=total,missed=sum(x[2] for x in parts))
    return info,parts


def measure(data,folder,split):
    primary=split=='test'
    side=256 if primary else 512
    meta=read(folder/'config.json')
    assert meta['split']==split and meta['dy']==1 and not meta['shared']
    refs={r['name']:r for r in read(folder/'rows.json') if r['method']=='L'}
    assert list(refs)==meta['names']
    hints=data/('prediction.z' if primary else 'hints.json')
    masks=data/'gt.zip'
    if primary:
        predictions=json.loads(zlib.decompress(hints.read_bytes()))
    else:
        predictions={n:r['indices'] for n,r in read(hints).items()}
        for p in (hints,masks):
            assert digest(p)==meta['inputs'][p.name]
    records=[]
    with zipfile.ZipFile(masks) as z:
        for name,r in refs.items():
            info,parts=counts(predictions[name],z.read(name),side)
            assert info['target']==r['target'] and info['predicted']==r['predicted']
            assert parts==[(v['id'],v['area'],v['missed']) for v in r['objects']]
            records.append(dict(split=split,name=name,**info))
    return records,dict(rows=digest(folder/'rows.json'),hints=digest(hints),mask=digest(masks),
                        config=meta['config_sha256'],images=len(records))


def run(a):
    a.out.mkdir(exist_ok=False)
    results=[]
    ledger={'source':digest(Path(__file__))}
    for split,path in [('test',a.inputs),('IRSTD-1K',a.inputs/'native'),('SIRST',a.external/'SIRST')]:
        folder=a.root/('test' if split=='test' else 'external')/split
        entries,ledger[split]=measure(path,folder,split)
        results.extend(entries)
        print(split,len(entries),'images checked',flush=True)
    with (a.out/'overlap.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,list(results[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(results)
    ledger['table']=digest(a.out/'overlap.csv')
    (a.out/'source.json').write_text(json.dumps(ledger,indent=1)+'\n')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('dynamic-1227'))
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--external',type=Path,default=Path('dynamic-1227/crossprep'))
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
