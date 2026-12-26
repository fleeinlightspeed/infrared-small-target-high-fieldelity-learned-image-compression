"""Recalculate mask counts on the cloud CPU using the official labels and raw predictions."""
import io
from PIL import Image
from scipy.ndimage import label
from native_stats import *

def stats(truth,labels,record):
    indices=record['indices']
    mask=np.zeros_like(truth)
    mask.flat[indices]=True
    target=int(truth.sum())
    true=int((mask&truth).sum())
    hits=int(np.unique(labels[mask&truth]).size)
    assert (true,int(mask.sum())-true,target-true,hits)==tuple(record[k]for k in ('tp','fp','fn','hit'))
    return mask

def verify_all(n):
    base=root/'tables/external/metrics'
    if not base.is_dir():base=root/'gpu/validated/tables/external/metrics'
    assert n in (32,201) and len(names('test'))>=n
    fmt=readj(root/'inputs/native/integrity.json')
    counts=0
    with zipfile.ZipFile(root/'inputs/native/gt.zip')as arc:
        for name in names('test')[:n]:
            source=arc.read(name)
            assert fmt['files'][name]['gt']==hashlib.sha256(source).hexdigest()
            with Image.open(io.BytesIO(source))as f:gt=np.asarray(f.convert('L'))>0
            lab,num=label(gt,np.ones((3,3)))
            detail=readj(base/(name[:-4]+'.json'))
            stats(gt,lab,detail['original'])
            core=stats(gt,lab,detail['hint'])
            area=np.bincount(lab.ravel(),minlength=num+1)
            overlap=np.bincount(lab[core],minlength=num+1)
            for record in detail['outputs'].values():
                stats(gt,lab,record['detection'])
                assert len(record['objects'])==num
                for j,obj in enumerate(record['objects'],1):
                    assert j==obj['obj'] and obj['area']==area[j]and obj['hit']==int(overlap[j]!=0)
                counts+=1
    print(n,'official masks checked;',counts,'reconstructions with TP FP FN and connected components verified')
if __name__=='__main__':verify_all(int(sys.argv[1]))
