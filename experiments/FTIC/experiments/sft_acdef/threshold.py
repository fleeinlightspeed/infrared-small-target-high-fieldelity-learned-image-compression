import sys,hashlib,json,zlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
here=Path(__file__).resolve().parent
root=here.parent/'roi3'
sys.path.insert(0,str(root/'boxes'))
from detect import load,predict,rectangles
torch.set_num_threads(4)
net=load(str(root/'boxes/NUDT'))
old=json.loads(zlib.decompress((here/'pred.z').read_bytes()))[1]
digest=hashlib.sha256()
rows={}
counts=np.zeros((2,3),dtype=int)
changed=0
for p in sorted((root/'full664/image').glob('*.png')):
    x=Image.open(p).convert('RGB')
    digest.update(x.tobytes())
    prob=predict(net,x)
    masks=[]
    for k,t in enumerate([.5,.4]):
        m=prob>t
        box,rect=rectangles(m)
        coords=[r['original'] for r in rect]
        if k==0: assert coords==old[p.name]
        else: rows[p.name]=coords
        counts[k]+=[m.sum(),len(rect),box.sum()]
        masks.append(box)
    changed+=int(not np.array_equal(*masks))
    if len(rows)%100==0: print(len(rows),flush=True)
assert len(rows)==664
(here/'pred04.z').write_bytes(zlib.compress(json.dumps([digest.hexdigest(),rows]).encode(),9))
print('verified',len(rows),digest.hexdigest(),'changed',changed,'counts',counts)
