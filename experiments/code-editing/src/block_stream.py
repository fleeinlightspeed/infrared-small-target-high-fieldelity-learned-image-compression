"""Fixed-width low-bit residual blocks. No gradient, trial encodes or candidate reconstruction."""
from anchor_stream import layout,BASE,dimensions
from scipy.ndimage import label,find_objects
import numpy as np
MAGIC=b'FB21'
WIDE=np.array([.875,1.875,3.5,6.25],np.float32)
SCALE=np.array([2.**((j-14)/4)for j in range(32)],np.float32)
SUPPORT={small:np.array([(v,u)for v in range(-2,3)for u in range(-2,3)
        if (abs(v)<=1 and abs(u)<=1 if small else abs(v)+abs(u)<=3)],np.int32)for small in (False,True)}
assert len(SUPPORT[True])==9 and len(SUPPORT[False])==21
def encode_values(t,small):
    a=np.abs(t)
    if small:
        q=1.+2.*(a>a.mean()*(2./1.65))
        scale=float((a*q).sum()/(q*q).sum())
        index=int(np.argmin(np.abs(SCALE-scale)))
        data=index
        signs=(t<0).astype(np.uint8)
        codes=2*signs+(q>1)
        for symbol in codes:data=(data<<2)|int(symbol)
    else:
        index=int(np.argmin(np.abs(WIDE-a.mean())))
        data=4+index
        for symbol in t<0:data=(data<<1)|int(symbol)
    return data

def decode_values(data):
    if data<1<<23:
        bits=(data>>np.arange(16,-1,-2))&3
        val=(1-2*(bits>>1))*(1+2*(bits&1))
        return True,SCALE[data>>18]*val.astype(np.float32)
    bits=(data>>np.arange(20,-1,-1))&1
    return False,WIDE[(data>>21)&3]*(1-2*bits).astype(np.float32)

def pick(a,labels,box,i,small):
    # Single vectorized reduction restricted to the predicted component.
    s=SUPPORT[small]
    v,u=box
    y,x=np.nonzero(labels[v,u]==i);y+=v.start;x+=u.start
    rows=y[:,None]+s[None,:,0]+2
    cols=x[:,None]+s[None,:,1]+2
    t=a[rows,cols]
    correct=labels[rows.clip(2,labels.shape[0]+1)-2,cols.clip(2,labels.shape[1]+1)-2]==i
    j=int((np.abs(t)*correct).sum(1).argmax())
    return int(y[j]),int(x[j]),encode_values(t[j],small)

def block_side(error,core,limit):
    a=np.asarray(error,dtype=np.float32)
    c=np.asarray(core,bool)
    if a.shape!=c.shape or a.ndim!=2 or not np.isfinite(a).all():raise ValueError('arrays')
    prefix,_=layout(a.shape,3)
    ids,n=label(c,np.ones((3,3)))
    if n>255:raise ValueError('too many components')
    areas=np.bincount(ids.ravel());records=[]
    padded=np.pad(a,2)
    for i,box in enumerate(find_objects(ids),1):
        y,x,q=pick(padded,ids,box,i,areas[i]<=limit)
        records.append(((y<<(4*prefix))+x).to_bytes(prefix,'big')+q.to_bytes(3,'big'))
    return b''.join(records)+bytes([n])

def recover(side,shape):
    prefix,_=layout(shape,3)
    stride=prefix+3
    if not side or len(side)!=1+stride*side[-1]:raise ValueError('block trailer')
    residual=np.zeros(shape,np.float32)
    site=np.zeros(shape,np.uint8)
    centers=set()
    for off in range(0,len(side)-1,stride):
        position=int.from_bytes(side[off:off+prefix],'big')
        row,col=divmod(position,1<<(4*prefix))
        if row>=shape[0] or col>=shape[1]or position in centers:raise ValueError('invalid block center')
        centers.add(position)
        key,vec=decode_values(int.from_bytes(side[off+prefix:off+stride],'big'))
        yy,xx=(SUPPORT[key]+np.array([row,col])).T
        ok=(yy>=0)&(yy<shape[0])&(xx>=0)&(xx<shape[1])
        y=yy[ok];x=xx[ok];w=vec[ok]
        first=site[y,x]==0
        residual[y[first],x[first]]=w[first]
        site[y,x]=1
    return residual,site

def attach(frame,side):
    if frame[:4]!=BASE:raise ValueError('expected FLX1')
    k,_=layout(dimensions(frame),3)
    if not side or len(side)!=1+(k+3)*side[-1]:raise ValueError('block syntax')
    return MAGIC+frame[4:]+side
def separate(blob):
    if blob[:4]!=MAGIC:raise ValueError('expected FB21')
    shape=dimensions(blob)
    k,_=layout(shape,3)
    end=len(blob)-1-(k+3)*blob[-1]
    if end<28:raise ValueError('missing main frame')
    d,m=recover(blob[end:],shape)
    return BASE+blob[4:end],d,m
