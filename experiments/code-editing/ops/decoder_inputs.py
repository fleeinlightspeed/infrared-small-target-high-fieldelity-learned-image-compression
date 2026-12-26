"""Prepare only publicly distributed training images. Test annotations stay separate."""
from pathlib import Path
import hashlib,io,json,zipfile,zlib
root=Path(__file__).resolve().parents[1]
inputs=root/'inputs'
def read_set(f):return (inputs/(f+'.txt')).read_text().splitlines()
def prepare():
    dest=inputs/'correction';dest.mkdir(parents=True,exist_ok=True)
    train=read_set('train');test=read_set('test')
    assert len(set(train))==len(train)==663 and len(set(test))==len(test)==664 and not set(train)&set(test)
    raw=root/'cache/published.zip'
    if not raw.is_file():raw=root.parent/'roi3/published.zip'
    with raw.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='45bb0f23a6cdf864154220806e55aecb8743a30c37dc9eb5910ee2c9bb20db0e'
    h=hashlib.sha256()
    with zipfile.ZipFile(raw) as public,zipfile.ZipFile(io.BytesIO(public.read('NUDT-SIRST.zip')))as db,zipfile.ZipFile(inputs/'raw.zip')as subset,zipfile.ZipFile(dest/'train.zip','w')as out:
        for n in test:
            assert db.read('images/'+n)==subset.read(n)
        for k,n in enumerate(train):
            blob=db.read('images/'+n)
            h.update(blob)
            if k<16:assert subset.read(n)==blob
            out.writestr(zipfile.ZipInfo(n),blob)
    rawp=dest/'train_predictions.z'
    if not rawp.exists():
        _,all_cores=json.loads(zlib.decompress((root.parent/'night-study/reference/cores.z').read_bytes()))
        current=json.loads(zlib.decompress((inputs/'prediction.z').read_bytes()))
        assert all(current[n]==all_cores[n]for n in test+train[:16])
        rawp.write_bytes(zlib.compress(json.dumps({k:all_cores[k] for k in train},separators=(',',':')).encode()))
    cues=json.loads(zlib.decompress(rawp.read_bytes()))
    assert list(cues)==train and all(len(a)==len(set(a))and min(a,default=0)>=0 and max(a,default=0)<65536 for a in cues.values())
    summary=dict(train=663,test=664,train_content=h.hexdigest(),train_inputs=hashlib.sha256((dest/'train.zip').read_bytes()).hexdigest(),
                 cues=hashlib.sha256(rawp.read_bytes()).hexdigest())
    path=dest/'inputs.json'
    if path.exists():assert json.loads(path.read_text())==summary
    else:path.write_text(json.dumps(summary,indent=1))
    print(summary)
if __name__=='__main__':prepare()
