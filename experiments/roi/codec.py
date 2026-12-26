"""Adapters for image-level rANS packets. No mask is passed to decode()."""
import struct,torch,math
import torch.nn.functional as F
from compressai.ans import RansEncoder,RansDecoder
from nets import load
HDR=struct.Struct('>3sBHHHI') # signature+version, model, h,w, rate in 1e-4, z length
KEYS=['song','kao','jin']
def jin_y(m,x,mask):
    s=F.max_pool2d(mask,2)
    imp=torch.where(s>.85,1.,.01)
    features=m.g_a(x,x.shape[2:])
    importance=m.softsign(m.tanh(m.sub_impor_net(features)))
    return m.g_a6(features)*(importance+torch.sigmoid(m.simi_net(imp)))
def context(c,window):
    # Equivalent to output at (2,2) from CausalAttentionModule on each 5x5 patch.
    # Skip the other 24 windows. The 12 accessible sites are all strictly earlier.
    n,t,d=window.shape
    x=window*c.mask.to(window.device)
    q,k,v=c.qkv(c.norm1(x)).reshape(n,t,3,c.num_heads,d//c.num_heads).permute(2,0,3,1,4)
    b=c.relative_position_bias_table[c.relative_position_index].permute(2,0,1)
    a=c.softmax(((q*c.scale)@k.transpose(-1,-2))+b)
    y=((a@v).transpose(1,2).reshape(n,t,d)+x).sum(1)
    return c.proj(c.mlp(c.norm2(y))+y)
def causal(m,p,y=None,stream=None):
    # Sites of equal 3*i+j form independent groups within a causal 5x5 window.
    g=m.gaussian_conditional
    table=(g.quantized_cdf.tolist(),g.cdf_length.tolist(),g.offset.tolist())
    if stream is not None:
        dec=RansDecoder()
        dec.set_stream(stream)
    _,c,h,w=p.shape
    buf=p.new_zeros((h+4,w+4,c//2))
    delta=torch.arange(5,device=p.device)
    symbols,indices=[],[]
    for t in range(3*(h-1)+w):
        i=torch.arange(max(0,(t-w+3)//3),min(h,t//3+1),device=p.device)
        j=t-3*i
        win=buf[i[:,None,None]+delta[:,None],j[:,None,None]+delta].reshape(len(i),25,-1)
        ctx=context(m.context_prediction,win)
        pars=torch.cat((p[0,:,i,j].T,ctx),dim=1)[:,:,None,None]
        sc,mu=m.entropy_parameters(pars).flatten(1).chunk(2,1)
        mu=mu.round()  # preserve the integer lattice used in the released forward()
        idx=torch.searchsorted(g.scale_table,sc.contiguous()).clamp_max(len(g.scale_table)-1)
        if stream is None:
            sym=y[0,:,i,j].T.round()-mu
            symbols.append(sym)
            indices.append(idx)
        else:
            sym=p.new_tensor(dec.decode_stream(idx.flatten().tolist(),*table)).view_as(mu)
        buf[i+2,j+2]=sym+mu
    if stream is None:
        stream=RansEncoder().encode_with_indexes(torch.cat(symbols).int().flatten().tolist(),
                                                 torch.cat(indices).flatten().tolist(),*table)
    return stream,buf[2:-2,2:-2].permute(2,0,1)[None].contiguous()
def encode(m,k,x,roi,rate):
    h,w=x.shape[-2:]
    q=int(round(rate*10000))
    rate=q/10000
    if k=='song':
        out=m.compress(x,roi)
        ys,zs=[s[0] for s in out['strings']]
        expected=None
    else:
        if k=='kao':
            y,_=m.g_a(x,torch.full_like(roi,rate),(h,w),roi)
        else:
            y=jin_y(m,x,roi)
        z=m.h_a(y,(h,w))
        zs=m.entropy_bottleneck.compress(z)[0]
        zh=m.entropy_bottleneck.decompress([zs],z.shape[-2:])
        p=m.h_s(zh,(h,w))
        if k=='kao':
            sc,mu=p.chunk(2,1)
            g=m.gaussian_conditional
            ys=g.compress(y,g.build_indexes(sc),means=mu)[0]
            expected=(y-mu).round()+mu
        else:
            ys,expected=causal(m,p,y=y)
    return HDR.pack(b'RC1',KEYS.index(k),h,w,q,len(zs))+zs+ys,expected
def decode(m,k,b):
    sig,idx,h,w,q,n=HDR.unpack_from(b)
    assert sig==b'RC1' and KEYS[idx]==k and h%64==w%64==0
    z,y=b[HDR.size:HDR.size+n],b[HDR.size+n:]
    shape=(h//64,w//64)
    if k=='song':
        return m.decompress([[y],[z]],shape)['x_hat'],None
    zh=m.entropy_bottleneck.decompress([z],shape)
    p=m.h_s(zh,(h,w))
    if k=='kao':
        sc,mu=p.chunk(2,1)
        g=m.gaussian_conditional
        yh=g.decompress([y],g.build_indexes(sc),means=mu)
        x,_=m.g_s(yh,(h,w),yh.new_full((1,1,h//16,w//16),q/10000))
    else:
        _,yh=causal(m,p,stream=y)
        x=m.g_s(yh,(h,w))
    return x.clamp(0,1),yh
