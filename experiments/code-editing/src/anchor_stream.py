"""An optional luminance residual trailer for FLX1. Encoder access is prediction-only."""
import struct
import numpy as np
from scipy.ndimage import label,find_objects

MAGS={1:b'FR11',3:b'FR31'}
BASE=b'FLX1'
def layout(shape,kind):
    h,w=shape
    if not(0<h<=4096 and 0<w<=4096) or kind not in MAGS:raise ValueError('dimensions or profile')
    prefix=2 if max(h,w)<=256 else 3
    return prefix,1 if kind==1 else 3

def pack_side(error,core,kind):
    """One fixed length record per connected component. One pass, no coding trials."""
    a=np.asarray(error)
    c=np.asarray(core,dtype=bool)
    if a.ndim!=2 or c.shape!=a.shape or not np.isfinite(a).all():raise ValueError('invalid inputs')
    address,width=layout(a.shape,kind)
    ids,n=label(c,np.ones((3,3),np.uint8))
    if n>255:raise ValueError('too many components for profile')
    records=[]
    for i,(v,u) in enumerate(find_objects(ids),1):
        y,x=np.nonzero(ids[v,u]==i);y+=v.start;x+=u.start
        values=a[y,x]
        # np.nonzero returns raster order. Break equal-magnitude ties in that order.
        order=np.argsort(-np.abs(values),kind='stable')
        j=order[0];row=int(y[j]);col=int(x[j])
        place=(row<<(4*address))|col
        if kind==1:
            code=int(np.clip(np.rint(4.*values[j]),-128,127))&255
        else:
            q=np.clip(np.rint(values*.5),-7,7).astype(np.int32)
            code=int(q[j])&15
            dy,dx=y-row,x-col
            near=(dy>=-4)&(dy<4)&(dx>=-4)&(dx<4)
            other=order[1:][near[order[1:]]][:2]
            for k in range(2):
                field=8  # -8 is the sole padding code, with both coordinate fields zero
                if k<len(other):
                    z=other[k]
                    field=(int(dy[z]+4)<<7)|(int(dx[z]+4)<<4)|(int(q[z])&15)
                code=(code<<10)|field
        records.append(place.to_bytes(address,'big')+code.to_bytes(width,'big'))
    return b''.join(records)+bytes([n])

def unpack_side(blob,shape,kind):
    address,width=layout(shape,kind)
    if not blob or len(blob)!=1+blob[-1]*(address+width):raise ValueError('invalid trailer length')
    r=np.zeros(shape,np.float32);m=np.zeros(shape,np.uint8)
    def add(y,x,val):
        if not(0<=y<shape[0] and 0<=x<shape[1]) or m[y,x]:raise ValueError('invalid anchor')
        r[y,x]=val;m[y,x]=1
    for k in range(blob[-1]):
        offset=k*(address+width)
        location=int.from_bytes(blob[offset:offset+address],'big')
        i,j=divmod(location,1<<(address*4))
        bits=int.from_bytes(blob[offset+address:offset+address+width],'big')
        if kind==1:
            add(i,j,(bits if bits<128 else bits-256)*.25)
        else:
            code=bits>>20
            if code==8:raise ValueError('missing peak')
            add(i,j,2*(code if code<8 else code-16))
            pad=False
            for field in ((bits>>10)&1023,bits&1023):
                if field==8:pad=True;continue
                code=field&15
                if code==8 or pad:raise ValueError('invalid padding')
                row=i+(field>>7)-4;col=j+((field>>4)&7)-4
                add(row,col,2*(code if code<8 else code-16))
    return r,m

def dimensions(frame):
    if len(frame)<28:raise ValueError('missing FLX1 header')
    return struct.unpack_from('>2I',frame,4)
def wrap(frame,side,kind):
    if frame[:4]!=BASE:raise ValueError('expected original FLX1')
    a,b=layout(dimensions(frame),kind)
    if not side or len(side)!=(a+b)*side[-1]+1:raise ValueError('bad trailer')
    return MAGS[kind]+frame[4:]+side
def unwrap(frame):
    shape=dimensions(frame)
    if frame[:4]==BASE:
        layout(shape,1)
        return frame,np.zeros(shape,np.float32),np.zeros(shape,np.uint8)
    reverse={v:k for k,v in MAGS.items()}
    if frame[:4]not in reverse:raise ValueError('missing profile')
    kind=reverse[frame[:4]]
    a,b=layout(shape,kind)
    end=len(frame)-1-(a+b)*frame[-1]
    if end<28:raise ValueError('missing base')
    side,mask=unpack_side(frame[end:],shape,kind)
    return BASE+frame[4:end],side,mask
