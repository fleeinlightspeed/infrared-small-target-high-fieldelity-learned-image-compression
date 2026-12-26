"""Additional byte-counting check for Xu's uncentered, rounded z; not the original rate metric."""
from pack import *
from fit import save_text,store_numpy
class XuCoder(Coder):
 def __init__(self,m):
  super().__init__(m)
  m.med=torch.zeros_like(m.med)
 def zencode(self,r,i):
  assert i==0
  ix=np.repeat(np.arange(r.shape[1]),r.shape[2]*r.shape[3]).tolist()
  return RansEncoder().encode_with_indexes(r.int().flatten().tolist(),ix,*self.tables_z(0))
 def zdecode(self,b,i,shape):
  assert i==0
  c=self.m.med.shape[1]
  ix=np.repeat(np.arange(c),math.prod(shape)).tolist()
  r=RansDecoder().decode_with_indexes(b,ix,*self.tables_z(0))
  r=torch.tensor(r,dtype=torch.float32,device=DEVICE).view(1,c,*shape)
  return r,r
 def encode(self,*args,**kwargs):
  b=super().encode(*args,**kwargs);assert b[:4]==b'BHP1'
  return b'BXA1'+b[4:]
 def decode(self,b):
  assert b[:4]==b'BXA1'
  return super().decode(b'BHP1'+b[4:])
@torch.no_grad()
def convert(name,steps):
 root=HERE/'runs/Author'
 inp=root/(name[:-4]+'_'+str(steps))
 info=json.loads(inp.with_suffix('.json').read_text());assert info['name']==name
 coder=XuCoder(Model('B'))
 data=Images();x,c,box=data.read([name])
 codes=np.load(inp.with_suffix('.npz'),allow_pickle=False)
 packets=[]
 for postfix in ['0','']:
  if postfix:
   # Obtain the exact initial indices from a fresh forward pass, independent of the optimizer.
   y0=coder.net.g_a(x);z0=coder.net.h_a(y0.abs())
   q,r=y0.round(),z0.round()
   if np.array_equal(codes['y0'],codes['y']):
    # Early driver used Parameter(t) sharing t's storage. Reconstitute diagnostic arrays only.
    store_numpy(inp.with_suffix('.npz'),y=codes['y'],z=codes['z'],y0=y0.cpu().numpy(),z0=z0.cpu().numpy())
  else:
   q,r=[torch.from_numpy(codes[k]).to(DEVICE).round()for k in ['y','z']]
  packet,im=coder.checked(q,r)
  qy,rz,decoded,_,_=coder.decode(packet)
  unclip=coder.net.g_s(qy)
  xmse=F.mse_loss(x,unclip).item()*65025
  source=info['init'] if postfix else info['trajectory'][-1]
  assert abs(xmse-source['mse'])<.001,(xmse,source['mse'])
  fn=inp.name+('_init.bin' if postfix else '_edited.bin')
  (root/fn).write_bytes(packet)
  packets.append(dict(file=fn,bytes=len(packet),sha=sha(packet),recon_mse=xmse,psnr=10*math.log10(65025/xmse),estimated_bpp=source['bpp_likelihood'],bpp=len(packet)*8./65536))
 print('packets',packets)
 save_text(inp.with_name(inp.name+'_packets.json'),packets)
if __name__=='__main__':convert(sys.argv[1],int(sys.argv[2]))
