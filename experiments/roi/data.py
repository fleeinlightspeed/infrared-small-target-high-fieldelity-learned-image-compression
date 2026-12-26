from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image

import os
root=Path(os.environ.get('ROI_DATA','/data/dataset'))
sets={'IR':'IRSTD-1K','NUDT':'NUDT_SIRST/1_1','SIRST':'SIRST/512_512/idx_320/output320_512'}
def pixels(path,fmt='RGB'):
    with Image.open(root/path) as img:
        return np.array(img.convert(fmt))
def scan(folder,split):
    d=Path(folder)/split
    for p in sorted((root/d/'image').glob('*.png')):
        src=d/'image'/p.name
        mask=d/'mask'/p.name
        gray=pixels(src,'L')
        m=pixels(mask,'L')
        assert gray.shape==m.shape and all(x%16==0 for x in m.shape)
        yield dict(src=str(src),mask=str(mask),target=int((m>0).sum()),shape=m.shape,
                   sha=hashlib.sha256(gray.tobytes()).hexdigest())
if __name__=='__main__':
    tests={k:list(scan(v,'test')) for k,v in sets.items()}
    seen={r['sha'] for rows in tests.values() for r in rows}
    train=[]
    for r in scan(sets['IR'],'train'):
        if r['sha'] not in seen:
            train.append(r)
            seen.add(r['sha'])
    data=dict(train=train[20:],val=train[:20],**tests)
    for k,rows in data.items():
        print(k,len(rows),len({r['sha'] for r in rows}),sum(r['target']==0 for r in rows),set(r['shape'] for r in rows))
    assert all(len(rows)==n for rows,n in zip(tests.values(),[201,664,96]))
    Path('data.json').write_text(json.dumps(data,indent=1))
