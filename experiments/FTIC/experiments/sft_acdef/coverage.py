import numpy as np
import csv, json,zlib
from pathlib import Path
from PIL import Image
from scipy.ndimage import label
base=Path(__file__).resolve().parent
pred=[json.loads(zlib.decompress((base/f).read_bytes()))[1] for f in ('pred.z','pred04.z')]
output=[]
for p in sorted((base.parent/'roi3/full664/mask').glob('*.png')):
    ids,n=label(np.asarray(Image.open(p))>0,np.ones((3,3)))
    r={'name':p.name,'n':n,'target':int((ids>0).sum())}
    masks=[]
    for suffix,group in zip(['05','04'],pred):
        m=np.zeros_like(ids,dtype=bool)
        for x,y,X,Y in group[p.name]:
            dx=(X-x+3)//4
            dy=(Y-y+3)//4
            m[max(0,y-dy):Y+dy,max(0,x-dx):X+dx]=True
        masks.append(m)
        r['pixels'+suffix]=int(m.sum())
        r['hits'+suffix]=int((np.unique(ids[m])>0).sum())
        r['covered'+suffix]=int((ids[m]>0).sum())
    r['changed']=int(not np.array_equal(*masks))
    output.append(r)
print({k:sum(r[k] for r in output) for k in list(output[0])[1:]})
print([r['name'] for r in output if r['changed']])
with (base/'coverage.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(output[0]))
    w.writeheader()
    w.writerows(output)
