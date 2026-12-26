"""Extract the original BasicIRSTD publication. Leave public pixels outside releases."""
import zipfile,hashlib,io,json
from pathlib import Path
here=Path(__file__).resolve().parents[1]
source=here/'cache/published.zip'
if not source.is_file():source=here.parent/'roi3/published.zip'
def digest(data):return hashlib.sha256(data).hexdigest()
def archive_sha(file):
    with file.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert archive_sha(source)=='45bb0f23a6cdf864154220806e55aecb8743a30c37dc9eb5910ee2c9bb20db0e'
place=here/'inputs/native'
place.mkdir(exist_ok=True,parents=True)
def put(archive,name,raw):
    info=zipfile.ZipInfo(name,(2026,12,26,0,0,0));info.compress_type=zipfile.ZIP_STORED
    archive.writestr(info,raw)
with zipfile.ZipFile(source)as outer,zipfile.ZipFile(io.BytesIO(outer.read('IRSTD-1K.zip')))as src:
    select=[]
    for split,n,limit in [('test',201,201),('train',800,2)]:
        names=[k+'.png'for k in src.read('img_idx/'+split+'_IRSTD-1K.txt').decode().strip().splitlines()]
        assert len(names)==len(set(names))==n
        names=sorted(names,key=lambda s:digest(('THU-HIT|20261226|'+s).encode()))[:limit]
        select+=names
        (place/(split+'.txt')).write_text(''.join(n+'\n'for n in names))
    assert len(set(select))==203
    items={}
    for k,d in [('raw','images'),('gt','masks')]:
        with zipfile.ZipFile(place/(k+'.zip'),'w')as output:
            for name in select:
                raw=src.read(d+'/'+name)
                put(output,name,raw)
                items.setdefault(name,{})[k]=digest(raw)
info=dict(archive=archive_sha(source),files=items,packs={k:archive_sha(place/k)for k in ['raw.zip','gt.zip','test.txt','train.txt']})
(place/'integrity.json').write_text(json.dumps(info,indent=1))
print(len(items),info['packs'])
