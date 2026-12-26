"""Prediction-only weight sums. These are neither percentages of bytes nor of gradients."""
import json,zlib,csv,numpy as np,math
from scipy.ndimage import label,find_objects,maximum_filter
from analyze import root,output
def span(sl):
    mid=(sl.start+sl.stop)/2
    half=max(8,.75*(sl.stop-sl.start))
    return slice(max(0,math.floor(mid-half)),min(256,math.ceil(mid+half)))
def data():
    d=json.loads(zlib.decompress((root/'inputs/prediction.z').read_bytes()))
    names=(root/'inputs/test.txt').read_text().splitlines()
    res=[]
    for name in names:
        core=np.zeros((256,256),bool)
        core.flat[d[name]]=True
        box=np.zeros_like(core)
        for y,x in find_objects(label(core,np.ones((3,3)))[0]):
            box[span(y),span(x)]=True
        halo=maximum_filter(core,size=3)
        wm=.80*core+.18*halo+.02*box+.002
        n=core.sum();f=core.size-n
        assert np.all(box[core]) and np.allclose(wm[core],1.002)
        res.append(dict(name=name,pred=int(n),halo_px=int(halo.sum()),box_px=int(box.sum()),p1=n*100/core.size,
            p5=100*n/(n+.2*f),p25=100*25*n/(25*n+f),p501=100*501*n/(501*n+f),pZ=100*wm[core].sum()/wm.sum()))
    return res
if __name__=='__main__':
    rows=data()
    output(root/'tables/weight_mass.csv',rows)
    out=[]
    for n in (1,32,len(rows)):
        r={k:round(float(np.mean([a[k]for a in rows[:n]])),6) for k in rows[0]if k!='name'}
        print(n,r);out.append(dict(n=n,**r))
    (root/'tables/weights.json').write_text(json.dumps(out,indent=1))
