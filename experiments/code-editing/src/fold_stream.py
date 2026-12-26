"""Small modulo records for decoders with an already available A image."""
from anchor_stream import BASE,layout,dimensions
from scipy.ndimage import label,find_objects,uniform_filter
import numpy as np
MAGIC=b'FM24'
# FM24 fixes this shared decoder profile. Do not tune it on test pictures.
PROFILE={'bits': 2, 'texture': True, 'step': 4, 'coef': [3.5954591522353874, -1.5611331787329408, 0.5663879281961611, -0.17608007929524783]}
def support(b):
    if b not in (1,2,3,4):raise ValueError('precision')
    # Fixed offsets take a centered, compact support. Raster order breaks ties.
    g={1:(6,6),2:(4,4),3:(3,3),4:(2,3)}[b];h,w=g
    offsets=[(y,x)for y in range(-(h//2),h-h//2)for x in range(-(w//2),w-w//2)]
    return np.array(sorted(offsets,key=lambda p:(p[0]+(.5 if h%2==0 else 0))**2+(p[1]+(.5 if w%2==0 else 0))**2)[:24//b],np.int32)
GRID={b:support(b)for b in [1,2,3,4]}
def locations(gray,core,b,texture):
    if gray.shape!=core.shape or gray.ndim!=2 or not np.isfinite(gray).all():raise ValueError('planes')
    labels,n=label(core,np.ones((3,3)))
    if n>255:raise ValueError('component limit')
    u=np.rint(np.clip(gray,0.,255.)).astype('f')
    prior=np.abs(u-uniform_filter(u,3,mode='nearest')) if texture else np.zeros_like(u)
    weight=np.pad(1.+np.minimum(prior,12.)*.5,3)
    ids=np.pad(labels,3)
    result=[]
    for i,(rows,cols)in enumerate(find_objects(labels),1):
        y,x=np.nonzero(labels[rows,cols]==i)
        y+=rows.start;x+=cols.start
        v=y[:,None]+GRID[b][None,:,0]+3
        h=x[:,None]+GRID[b][None,:,1]+3
        total=(weight[v,h]*(ids[v,h]==i)).sum(1)
        # Deterministically favor centroids in uniform regions.
        offset=GRID[b].mean(0)
        rank=total-.00001*np.minimum((y+offset[0]-y.mean())**2+(x+offset[1]-x.mean())**2,200.)
        j=rank.argmax()
        result.append((int(y[j]),int(x[j])))
    return result
def phase(y,codes,b,step):
    period=(1<<b)*step
    center=(codes.astype(np.float64)+.5)*step-.5
    return (center-y+period*.5)%period-period*.5
def basis(dist,period):
    w=2.*np.pi/period
    return np.sin(dist[...,None]*(w*np.arange(1,5)))
def correction(y,codes,profile,plain=False):
    b=profile['bits'];step=profile['step']
    dist=phase(y,codes,b,step)
    if plain:return dist.astype(np.float32)
    mat=basis(dist,(1<<b)*step)
    return (mat@np.array(profile['coef'],float)).astype('f')
def encode_fold(gray,core,profile):
    b=profile['bits'];step=profile['step']
    prefix,_=layout(gray.shape,3)
    pts=locations(gray,core,b,profile['texture'])
    rgb=np.rint(np.clip(gray,0.,255.)).astype('i')
    codes=(rgb//step)%int(1<<b)
    pad=np.pad(codes,3)
    records=[]
    for y,x in pts:
        sample=GRID[b]+[y+3,x+3]
        code=0
        for symbol in pad[sample[:,0],sample[:,1]]:code=(code<<b)|int(symbol)
        records.append(((y<<(prefix*4))|x).to_bytes(prefix,'big')+code.to_bytes(3,'big'))
    return b''.join(records)+bytes([len(pts)])
def restore(side,y,profile,plain=False):
    h,w=y.shape;b=profile['bits']
    prefix,_=layout((h,w),3);stride=prefix+3
    if not side or len(side)!=side[-1]*stride+1:raise ValueError('invalid length')
    m=np.zeros_like(y,np.uint8);d=np.zeros_like(y,np.float32)
    items=set()
    for off in range(0,len(side)-1,stride):
        key=int.from_bytes(side[off:off+prefix],'big')
        row,col=divmod(key,1<<(4*prefix))
        if row>=h or col>=w or key in items:raise ValueError('coordinate')
        items.add(key)
        num=int.from_bytes(side[off+prefix:off+stride],'big')
        codes=(num>>np.arange(24-b,-1,-b))&((1<<b)-1)
        i,j=(GRID[b]+[row,col]).T
        valid=(i>=0)&(i<h)&(j>=0)&(j<w)
        a=i[valid];x=j[valid];t=codes[valid]
        first=m[a,x]==0
        d[a[first],x[first]]=correction(y[a[first],x[first]],t[first],profile,plain)
        m[a,x]=1
    return d,m
def wrap_fold(frame,side):
    prefix,_=layout(dimensions(frame),3)
    if frame[:4]!=BASE or not side or len(side)!=1+side[-1]*(prefix+3):raise ValueError('packet')
    return MAGIC+frame[4:]+side
def parts_fold(blob):
    if len(blob)<29 or blob[:4]!=MAGIC:raise ValueError('missing FM24 frame')
    prefix,_=layout(dimensions(blob),3)
    off=len(blob)-1-(prefix+3)*blob[-1]
    if blob[:4]!=MAGIC or off<28:raise ValueError('frame')
    return BASE+blob[4:off],blob[off:]
