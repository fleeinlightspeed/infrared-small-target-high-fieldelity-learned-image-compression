"""Second-detector components outside the original prompt. No GT input."""
from base import *
from dna_detect import Independent
from fit import save_text
import argparse

def supplemental(out,original_box):
    other=out.astype(bool)
    occupied=original_box.astype(bool)
    assert other.shape==occupied.shape==(256,256)
    ids,count=label(other,np.ones((3,3)))
    intersect=np.bincount(ids[occupied],minlength=count+1)
    keep=(intersect==0)
    keep[0]=False
    return keep[ids],int(keep.sum())

def expanded(core,box,more):
    assert not bool((box&more).any())and not bool((core&~box).any())
    full=core|more
    region=box.copy()
    for i,j in find_objects(label(more,np.ones((3,3)))[0]):
        region[span(i),span(j)]=True
    assert np.all(region>=full)
    return full,region

def checks():
    c=np.zeros((256,256),bool)
    c[5,5]=True;b=c.copy();b[:14,:14]=True
    p=c.copy();p[13,13]=1;p[14,14]=1;p[32,32]=1;p[255,255]=1
    m,n=supplemental(p,b)
    assert n==2 and m.sum()==2 and m[255,255]and not m[14,14]
    u,v=expanded(c,b,m)
    assert u.sum()==3 and v[255,255]and v[32,32]and v.sum()==14**2+17**2+9**2
    assert not supplemental(c,b)[0].any()
    print('connected-component and border checks passed')

def datafile(split):return HERE/'inputs'/('rescue_'+split+'.json')
def seq(split):
    count=16 if split=='train'else 664
    names=(HERE/'inputs'/(split+'.txt')).read_text().splitlines()[:count]
    assert len(set(names))==count
    return names

@torch.no_grad()
def gather(split):
    assert torch.are_deterministic_algorithms_enabled() and DEVICE=='cpu'
    data=Images();model=Independent()
    rows={}
    for i,name in enumerate(seq(split)):
        x,c,b=data.read([name]);mask=model.input(x)
        box=b[0,0].bool().numpy()
        extra,num=supplemental(mask,box)
        full,region=expanded(c[0,0].bool().numpy(),box,extra)
        pixels=np.flatnonzero(mask)
        rows[name]=dict(secondary=pixels.tolist(),sha=sha(pixels.astype('<i4').tobytes()),
            extra=np.flatnonzero(extra).tolist(),components=num,core_count=int(full.sum()),box_count=int(region.sum()))
        if i%100==0:print('secondary hint',split,i+1,flush=True)
    dest=datafile(split)
    if dest.exists():assert rows==json.loads(dest.read_text())
    else:save_text(dest,rows)
    print(split,'total',len(rows),'triggered',sum(int(k['components']>0)for k in rows.values()),
          'new components',sum(k['components']for k in rows.values()),'digest',sha(dest.read_bytes()),flush=True)
if __name__=='__main__':
    checks()
    for key in ('train','test'):gather(key)
