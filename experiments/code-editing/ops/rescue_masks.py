"""Recompute the secondary components and their intersections on the CPU.

Use --before only to audit predicted masks, without reading a label file.
"""
from pathlib import Path
from scipy.ndimage import label,find_objects
from PIL import Image
import numpy as np,io,zlib,zipfile,json,math,csv,hashlib,argparse
here=Path(__file__).resolve().parents[1]
def mask(positions):
    w=np.zeros((256,256),bool)
    w.flat[positions]=True
    assert np.flatnonzero(w).tolist()==positions
    return w

def boxes(mask):
    output=np.zeros_like(mask)
    def expand(cell):
        radius=max((cell.stop-cell.start)*.75,8.)
        mid=(cell.start+cell.stop)*.5
        return slice(max(0,int(math.floor(mid-radius))),min(256,int(math.ceil(mid+radius))))
    for a,b in find_objects(label(mask,np.ones((3,3)))[0]):
        output[expand(a),expand(b)]=True
    return output
def check(before=False):
    dest=here/'tables/rescue'
    if not dest.exists() and (here/'gpu/validated/tables').is_dir():dest=here/'gpu/validated/tables/rescue'
    core=json.loads(zlib.decompress((here/'inputs/prediction.z').read_bytes()))
    ref=next(f for f in (here/'checks/dna_raw_cpu_664.csv',here/'checks/CPU/dna_raw_cpu_664.csv')if f.is_file())
    with ref.open(encoding='utf-8-sig')as f:gold={r['name']:r['sha']for r in csv.DictReader(f)}
    pred=json.loads((here/'inputs/rescue_test.json').read_text())
    assert list(pred)==list(gold)==(here/'inputs/test.txt').read_text().splitlines()
    if not before:
        assert (dest/'decoded.json').is_file()
        assert [r['name']for r in json.loads((dest/'decoded.json').read_text())]==[k for k,r in pred.items()if r['extra']]
        truth=zipfile.ZipFile(here/'inputs/gt.zip')
    records=[];triggered=components=0
    for k,r in pred.items():
        c=mask(core[k]);b=boxes(c);d=mask(r['secondary']);m=mask(r['extra'])
        assert gold[k]==r['sha']==hashlib.sha256(np.flatnonzero(d).astype('<i4').tobytes()).hexdigest()
        secondary,n=label(d,np.ones((3,3)))
        unrepresented=np.setdiff1d(np.arange(1,n+1),np.unique(secondary[b]))
        assert np.array_equal(m,np.isin(secondary,unrepresented))
        assert (c|m).sum()==r['core_count'] and (b|boxes(m)).sum()==r['box_count']
        assert len(unrepresented)==r['components']
        triggered+=int(len(unrepresented)>0);components+=len(unrepresented)
        if before:continue
        with Image.open(io.BytesIO(truth.read(k)))as im:y=np.asarray(im.convert('L'))>0
        gt,nobs=label(y,np.ones((3,3)))
        matches=[]
        for ident in unrepresented:
            xx=secondary==ident
            matches.append(dict(size=int(xx.sum()),targets=np.unique(gt[y&xx]).tolist(),overlap=int((y&xx).sum())))
        def hits(z):return np.unique(gt[y&z]).tolist()
        records.append(dict(name=k,objects=nobs,count=int(y.sum()),primary=hits(c),inside=hits(b),
                            extra=hits(m),details=matches))
    print('secondary',len(pred),'masks matched previous CPU run, triggered',triggered,'components',components)
    if not before:
        truth.close()
        file=dest/'overlaps.json'
        if file.exists():assert json.loads(file.read_text())==records
        else:file.write_text(json.dumps(records,allow_nan=False))
        print('checked all ground-truth component intersections')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--before',action='store_true')
    check(**vars(p.parse_args()))
