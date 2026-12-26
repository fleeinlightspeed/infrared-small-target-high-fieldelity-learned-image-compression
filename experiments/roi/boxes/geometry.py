"""Minimum-area rectangles on the convex hull of pixel cells, including rotations."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects
from scipy.spatial import ConvexHull
from detect import rectangles,save
def rotated(mask):
    out=np.zeros_like(mask,dtype=bool)
    ids,n=label(mask,np.ones((3,3)))
    records=[]
    for num,(ys,xs) in enumerate(find_objects(ids),1):
        y,x=np.where(ids[ys,xs]==num)
        p=np.column_stack([x+xs.start,y+ys.start])
        pts=(p[:,None,:]+np.array([[0,0],[0,1],[1,0],[1,1]])).reshape(-1,2)
        v=pts[ConvexHull(pts).vertices]
        d=np.roll(v,-1,axis=0)-v
        angles=np.unique(np.round(np.arctan2(d[:,1],d[:,0])%(np.pi/2),12))
        best=np.inf
        for a in angles:
            c,s=np.cos(a),np.sin(a)
            U=np.array([[c,-s],[s,c]])
            t=v@U
            lo,hi=t.min(0),t.max(0)
            area=np.prod(hi-lo)
            if area<best-1e-7:
                best=area
                basis=U
                center=(hi+lo)/2
                half=(hi-lo)*.75
        corners=(center+half*np.array([[-1,-1],[-1,1],[1,1],[1,-1]]))@basis.T
        left,top=np.maximum(0,np.floor(corners.min(0)+1e-8).astype(int))
        right,bot=np.minimum(mask.shape[::-1],np.ceil(corners.max(0)-1e-8).astype(int))
        gy,gx=np.mgrid[top:bot,left:right]
        xy=np.stack([gx+.5,gy+.5],-1)
        # Positive cell intersection along both rectangle axes and x,y (already clipped).
        ok=(np.abs(xy@basis-center)<half+.5*np.abs(basis).sum(0)-1e-8).all(-1)
        out[top:bot,left:right]|=ok
        records.append(dict(expanded=corners.tolist(),original_area=float(best)))
    assert not (mask&~out).any()
    return out,records
def test():
    for a in [np.zeros((9,11),bool),np.eye(10,dtype=bool),np.ones((4,4),bool)]:
        for f in (rectangles,rotated):
            b,r=f(a)
            assert not np.any(a&~b)
    a=np.zeros((20,25),bool)
    a[4:8,6:14]=1
    a[-1,-1]=1
    b,r=rectangles(a)
    assert len(r)==2 and r[0]['expanded']==[4,3,16,9] and r[1]['expanded']==[23,18,25,20]
    assert np.array_equal(rotated(a)[0],b)
    a=np.zeros_like(a);a[4:8,4:8]=1;a[4:8,9:13]=1
    assert rectangles(a)[0].sum()==66
    assert rotated(np.eye(8,dtype=bool))[1][0]['original_area']<64
if __name__=='__main__':
    test()
    for p in Path('maps').glob('*/*/prediction.png'):
        region,records=rotated(np.asarray(Image.open(p))>0)
        save(p.parent/'rot_quality.png',(45+50*region).astype('uint8'))
        (p.parent/'rot_boxes.json').write_text(json.dumps(records))
    print('Geometry tests passed')
