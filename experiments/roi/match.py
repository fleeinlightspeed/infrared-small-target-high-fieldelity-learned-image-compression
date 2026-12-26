from data import *
from io import BytesIO
from zipfile import ZipFile
import random
root=Path('matched')
z=ZipFile('published.zip')
data=json.loads(Path('data.json').read_text())
for ds,n in [('NUDT','NUDT-SIRST'),('IR','IRSTD-1K'),('SIRST','NUAA-SIRST')]:
    a=ZipFile(BytesIO(z.read(n+'.zip')))
    pick=random.Random(202603).sample(range(len(data[ds])),32)
    wanted={data[ds][i]['sha']:i for i in pick}
    found={}
    for p in a.namelist():
        if not p.startswith('images/') or not p.endswith('.png'):continue
        img=Image.open(BytesIO(a.read(p)))
        gray=img.convert('L')
        h=hashlib.sha256(gray.tobytes()).hexdigest()
        if h not in wanted:continue
        i=wanted[h]; r=data[ds][i]
        mask=Image.open(BytesIO(a.read(p.replace('images/','masks/')))).convert('L')
        if (np.array(mask)>0).sum()!=r['target']: continue
        found[i]=p
        for key,x in [('src',img),('mask',mask)]:
            out=root/r[key]
            out.parent.mkdir(parents=True,exist_ok=True)
            x.save(out)
    print(ds,len(found),list(found.items())[:3])
    Path(ds+'.json').write_text(json.dumps(found,indent=1))
