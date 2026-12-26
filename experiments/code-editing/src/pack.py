"""Self-contained code streams. Decoding only uses the selected backbone and a packet."""
from base import *
import tempfile,struct
from compressai.ans import RansEncoder,RansDecoder
from compressai.entropy_models.entropy_models import pmf_to_quantized_cdf
from range_coder import RangeEncoder,RangeDecoder
from coder import prepare_header,parse_header,encode_slice,decode_slice
DS=struct.Struct('>fb')
MODE='skip_local'
def read_npz(path):
 with np.load(path,allow_pickle=False) as a:
  q,r=[torch.from_numpy(a[k]).to(DEVICE).float().unsqueeze(0) for k in ('q','r')]
  return q,r,float(a['dy']),int(a['idx'])
def write_indices(path,idx):
 (q,r,dy,i)=idx
 with path.open('wb')as f:np.savez_compressed(f,q=q[0].short().cpu().numpy(),r=r[0].short().cpu().numpy(),dy=np.float32(dy),idx=np.int8(i))
class Coder:
 def __init__(self,m):
  self.m=m;self.net=m.net
  self.tables={};self.dir=tempfile.TemporaryDirectory()
  self.tmp=Path(self.dir.name)/'y.stream'
 def tables_z(self,i):
  # Discrete CDF of the entropy bottleneck at the selected step, one table per channel.
  if i not in self.tables:
   dz=2**(.5*i);eb=self.m.eb
   a=torch.arange(-128,129,device=DEVICE).float()*dz
   center=self.m.med[0]+a[None,None,:]
   lo=eb._logits_cumulative(center-.5*dz,True)
   hi=eb._logits_cumulative(center+.5*dz,True)
   s=torch.where(lo+hi>0,-1.,1.)
   probs=(torch.sigmoid(s*hi)-torch.sigmoid(s*lo)).abs()
   tail=(lo[:,:,:1].sigmoid()+(-hi[:,:,-1:]).sigmoid())
   pmf=torch.cat([probs,tail],-1)[:,0].cpu()
   tables=[pmf_to_quantized_cdf(t).tolist()for t in pmf]
   self.tables[i]=tables,[len(t)for t in tables],[-128]*len(tables)
  return self.tables[i]
 def zencode(self,r,i):
  if i==0:return self.m.eb.compress(r+self.m.med)[0]
  ix=np.repeat(np.arange(r.shape[1]),r.shape[2]*r.shape[3]).tolist()
  return RansEncoder().encode_with_indexes(r.int().flatten().tolist(),ix,*self.tables_z(i))
 def zdecode(self,b,i,shape):
  if i==0:
   z=self.m.eb.decompress([b],shape)
   return z,(z-self.m.med).round()
  c=self.m.med.shape[1]
  ix=np.repeat(np.arange(c),math.prod(shape)).tolist()
  r=RansDecoder().decode_with_indexes(b,ix,*self.tables_z(i))
  r=torch.tensor(r,dtype=torch.float32,device=DEVICE).view(1,c,*shape)
  return r*2**(.5*i)+self.m.med,r
 def dist(self,h,q,dy):
  mu,sd,lrp=self.net.tca(h,q*dy)
  return mu/dy,sd.clamp_min(.01)/dy,lrp
 @torch.no_grad()
 def encode(self,q,r,dy=1.,idx=0,explicit=False):
  assert q.shape[0]==1 and q.equal(q.round()) and r.equal(r.round())
  dy=float(np.float32(dy));n=self.net
  if not(.04<=dy<=8. and -3<=idx<=3):raise ValueError((dy,idx))
  zbytes=self.zencode(r,idx)
  shape=tuple(r.shape[-2:])
  z,rr=self.zdecode(zbytes,idx,shape)
  if not r.equal(rr):raise ArithmeticError('z encoder roundtrip')
  if self.m.name=='B':
   scale=n.h_s(z)/dy
   ix=n.gaussian_conditional.build_indexes(scale)
   ybytes=n.gaussian_conditional.compress(q,ix)[0]
   head=b''
  else:
   h=wire.hyper_features(n,z)
   mu,sd,_=self.dist(h,q,dy)
   head=prepare_header(q,MODE,n.num_slices)
   plan=parse_header(head,q.shape,MODE,n.num_slices)
   coder=RangeEncoder(str(self.tmp))
   for qs,ms,ss,pl in zip(q.chunk(n.num_slices,1),mu.chunk(n.num_slices,1),sd.chunk(n.num_slices,1),plan):
    encode_slice(n,coder,qs,ms,ss,pl)
   coder.close();ybytes=self.tmp.read_bytes()
  original=wire.frame_pack((256,256),shape,head,zbytes,ybytes)
  if explicit or dy!=1 or idx!=0:
   return (b'CEB1' if self.m.name=='B' else b'CEL1')+DS.pack(dy,idx)+original[4:]
  return (b'BHP1' if self.m.name=='B' else b'FLX1')+original[4:]
 @torch.no_grad()
 def decode(self,frame):
  dy,idx=1.,0
  magic=frame[:4];n=self.net
  if magic not in ((b'BHP1',b'CEB1') if self.m.name=='B' else (b'FLX1',b'CEL1')):raise ValueError(magic)
  if magic.startswith(b'CE'):
   dy,idx=DS.unpack_from(frame,4)
   if not(.04<=dy<=8. and -3<=idx<=3):raise ValueError('step')
   frame=frame[:4]+frame[4+DS.size:]
  (hw,sh,head,zb,yb)=wire.frame_unpack(b'FLX1'+frame[4:])
  assert hw==(256,256) and sh==(4,4)
  z,r=self.zdecode(zb,idx,sh)
  if self.m.name=='B':
   ix=n.gaussian_conditional.build_indexes(n.h_s(z)/dy)
   q=n.gaussian_conditional.decompress([yb],ix)
   image=n.g_s(q*dy).clamp(0.,1.)
  else:
   h=wire.hyper_features(n,z)
   q=h.new_zeros((1,n.M,sh[0]*4,sh[1]*4))
   correction=torch.zeros_like(q)
   self.tmp.write_bytes(yb);dec=RangeDecoder(str(self.tmp))
   for j,plan in enumerate(parse_header(head,q.shape,MODE,n.num_slices)):
    mu,sd,lrp=self.dist(h,q,dy)
    width=n.M//n.num_slices;sl=slice(j*width,(j+1)*width)
    q[:,sl]=decode_slice(n,dec,mu[:,sl],sd[:,sl],plan)[0]
    correction[:,sl]=lrp[:,sl]
   del dec
   image=n.g_s(q*dy+.5*correction.tanh()).clamp(0.,1.)
  return q,r,image,dy,idx
 @torch.no_grad()
 def checked(self,q,r,dy=1.,idx=0,explicit=False,check_rec=True):
  frame=self.encode(q,r,dy,idx,explicit)
  rq,rr,xh,dy2,i2=self.decode(frame)
  assert dy2==float(np.float32(dy)) and idx==i2 and torch.equal(q,rq) and torch.equal(r,rr), (int((q!=rq).sum()),int((r!=rr).sum()))
  if check_rec:
   target=self.m.run(q,r,dy,2**(.5*idx))[0]
   diff=(xh-target).abs().max().item()
   assert diff<2e-4, diff
  return frame,xh
if __name__=='__main__':
 with torch.no_grad():
  data=Images()
  for name in sys.argv[1:]:
   m=Model(name);codec=Coder(m)
   x,c,box=data.read(['000001.png']);y,z=m.enc(x,box)
   for i in [0,-3,3,1,-1,2,-2]:
    dy=1 if i==0 else float(np.float32(1-.08*i))
    q=(y/dy).round();r=(z/2**(.5*i)).round()
    frame,rec=codec.checked(q,r,dy,i)
    print(name,i,dy,len(frame),sha(frame)[:12],float((255*(x-rec)).square().mean()))
    if i==0 and name=='L':
     orig=HERE.parent/'Z-explained/000001-cpu-L.flx'
     if orig.exists():print('reference packet identical',orig.read_bytes()==frame)
     class Wrap:
      def g_a(self,x):return y
      def h_a(self,y):return z+m.med
      def __getattr__(self,k):return getattr(m.net,k)
     earlier=wire.encode(Wrap(),x,(256,256),MODE,codec.tmp)[0]
     assert earlier==frame,'baseline is different'
