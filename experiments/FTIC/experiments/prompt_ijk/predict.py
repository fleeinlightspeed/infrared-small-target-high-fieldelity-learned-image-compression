"""Run in the cloud with the public NUDT copy, no annotations."""
from pathlib import Path
import sys, io, zipfile, json, hashlib, zlib
from PIL import Image
import numpy as np
import torch
here=Path(__file__).resolve().parent
root=here.parent/'roi3'
sys.path.insert(0,str(root/'boxes'))
from detect import load,predict,rectangles
torch.set_num_threads(4)
z=zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(root/'published.zip').read('NUDT-SIRST.zip')))
assert hashlib.sha256((root/'boxes/NUDT.pt').read_bytes()).hexdigest()=='16df487cba46577d8ace25e6a114e9310e86040ee79337a03fafeb83ccf6a0fa'
net=load(str(root/'boxes/NUDT'))
expected,boxes=json.loads(zlib.decompress((here.parent/'sft_acdef/pred.z').read_bytes()))
digest=hashlib.sha256()
rows={}
for n in sorted(p for p in z.namelist() if p.startswith('images/') and p.endswith('.png')):
    x=Image.open(io.BytesIO(z.read(n))).convert('RGB')
    digest.update(x.tobytes())
    m=predict(net,x)>.5
    name=Path(n).name
    assert [r['original'] for r in rectangles(m)[1]]==boxes[name],name
    rows[name]=np.flatnonzero(m).tolist()
    if len(rows)%100==0: print(len(rows),flush=True)
assert len(rows)==1327 and digest.hexdigest()==expected
(here/'cores.z').write_bytes(zlib.compress(json.dumps([expected,rows]).encode(),9))
print('verified',len(rows),expected)
