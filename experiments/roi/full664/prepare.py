import hashlib,json,zipfile,io,sys
from pathlib import Path
from PIL import Image
import numpy as np
D=Path('full664')
rows=json.load(open('data.json'))['NUDT']
assert len(rows)==664 and len({r['sha'] for r in rows})==664
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
orig=zipfile.ZipFile(io.BytesIO(zipfile.ZipFile('published.zip').read('NUDT-SIRST.zip')))
summary=[]
for i,r in enumerate(rows):
    key=Path(r['src']).name
    assert 'NUDT_SIRST/1_1/test/' in r['src']
    img=Image.open(io.BytesIO(orig.read('images/'+key))).convert('RGB')
    mask=Image.open(io.BytesIO(orig.read('masks/'+key))).convert('L')
    assert digest(np.asarray(img.convert('L')))==r['sha'],key
    assert mask.size==img.size==(256,256) and (np.array(mask)>0).sum()==r['target'],key
    for name,im in [('image',img),('mask',mask)]:
        p=D/name/key;p.parent.mkdir(exist_ok=True)
        im.save(p)
    summary.append(dict(index=i,name=key,gray_sha=r['sha'],rgb_sha=digest(np.array(img)),mask_sha=digest(np.array(mask)),pixels=r['target']))
print(len(rows),'matched',sum(r['pixels'] for r in summary))
(D/'manifest.json').write_text(json.dumps(summary,indent=1))
