"""Backbones, prediction-only inputs, and quantized forward rates."""
import os, sys, math, json, io, zipfile, hashlib, zlib, time
from pathlib import Path
if os.environ.get('CE_STRICT')=='1':
 os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
from torch.nn import functional as F
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects
HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE/'lib'),str(HERE/'lib/codec')]
from compressai.models import ScaleHyperprior
from compressai.zoo import load_state_dict
from compressai.ops import LowerBound
from models.flic import FrequencyAwareTransFormer
from sft import analyze, augment
import run as wire
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
if os.environ.get('CE_STRICT')=='1':
 torch.use_deterministic_algorithms(True)
 torch.backends.cudnn.deterministic=True
 torch.backends.cudnn.benchmark=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(int(os.environ.get('CE_THREADS','2' if DEVICE=='cuda' else '4')))
def sync():
 if DEVICE=='cuda':torch.cuda.synchronize()
def now():
 sync();return time.perf_counter()
wire.now=now
def sha(b):return hashlib.sha256(b).hexdigest()
def torch_data(path,digest):
 with path.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest if sys.version_info>=(3,11) else sha(f.read())==digest
 return torch.load(path,weights_only=True,map_location='cpu')
def span(sl):
 mid=(sl.start+sl.stop)/2
 half=max(8,.75*(sl.stop-sl.start))
 return slice(max(0,math.floor(mid-half)),min(256,math.ceil(mid+half)))
def luma(x):return (((x[:,0]*.299+x[:,1]*.587)+x[:,2]*.114)*255.)[:,None]
class Images:
 def __init__(self):
  self.zip=zipfile.ZipFile(HERE/'inputs/raw.zip')
  self.cores=json.loads(zlib.decompress((HERE/'inputs/prediction.z').read_bytes()))
 def read(self,names):
  imgs=[];masks=[];boxes=[]
  for n in names:
   with Image.open(io.BytesIO(self.zip.read(n)))as im:x=np.array(im.convert('RGB'))
   assert x.shape==(256,256,3)
   c=np.zeros((256,256),np.float32);c.flat[self.cores[n]]=1
   b=np.zeros_like(c)
   for i,j in find_objects(label(c,np.ones((3,3)))[0]):b[span(i),span(j)]=1
   imgs.append(x);masks.append(c);boxes.append(b)
  x=torch.from_numpy(np.stack(imgs)).to(DEVICE).float().permute(0,3,1,2).contiguous()/255.
  c,b=[torch.from_numpy(np.stack(r)[:,None]).to(DEVICE) for r in (masks,boxes)]
  return x,c,b
class Model:
 def __init__(self,name='L'):
  self.name=name
  if name=='L':
   m=FrequencyAwareTransFormer()
   augment(m,'D')
   if os.environ.get('CE_L_CKPT'):
    from model_id import id_of
    ck=torch_data(Path(os.environ['CE_L_CKPT']),'23a618729365fe6746870f5e59f2e4fa6b981be60307ac5431dfbe0bf2a34d80')
    assert ck['epoch']==100 and ck['config']['group']=='L'
    assert id_of(ck['model'])=='3f63795312b537ab51d579a7230a01ea63e3723e668b5e77d96db872c53fcce5'
   else:
    p=HERE/'cache/L.pt'
    if not p.exists():p=HERE.parent/'night-study/weights/L.pt'
    ck=torch_data(p,'3457b7970ec740bd285adc33395a950dd39df405183c1b3676764ef9201bcdbc')
    assert ck['epoch']==100 and ck['group']=='L'
   m.load_state_dict(ck['model'],strict=True)
   m.eval().requires_grad_(False).to(DEVICE)
   m.entropy_bottleneck.update(force=True)
  elif name=='A':
   import anchor_a
   if os.getenv('CE_A_CKPT'):
    ck=torch_data(Path(os.environ['CE_A_CKPT']),anchor_a.SOURCE)
    assert ck['config']['group']=='A'
   else:
    p=HERE/'cache/A.pt'
    if not p.exists():p=HERE.parent/'night-study/weights/A.pt'
    ck=torch_data(p,anchor_a.INFERENCE)
    assert ck['group']=='A'
   assert ck['epoch']==100 and anchor_a.id_of(ck['model'])==anchor_a.MODEL
   m=FrequencyAwareTransFormer()
   m.load_state_dict(ck['model'],strict=True)
   m.eval().requires_grad_(False).to(DEVICE)
   m.entropy_bottleneck.update(force=True)
   assert not hasattr(m,'sft')
  else:
   assert name=='B'
   p=HERE/'cache/bmshj2018-hyperprior-1-7eb97409.pth.tar'
   ck=torch_data(p,'7eb97409f2dcdd46afdd3cab13d288b76aa787dc74cfc4794988aa7504bb71fe')
   m=ScaleHyperprior.from_state_dict(load_state_dict(ck))
   m.eval().requires_grad_(False).to(DEVICE)
   m.update(force=True)
  self.net=m
  self.eb=m.entropy_bottleneck
  self.med=self.eb._get_medians().unsqueeze(0)
  self.ybound=LowerBound(1./65536 if name in ('L','A') else 1e-9).to(DEVICE)
  self.zbound=LowerBound(1e-9).to(DEVICE)
  self.sbound=LowerBound(.01 if name in ('L','A') else .11).to(DEVICE)
 def enc(self,x,box):
  if self.name in ('L','A'):y,z=analyze(self.net,x,box)
  else:
   y=self.net.g_a(x);z=self.net.h_a(y.abs())
  return y,z-self.med
 def zlog(self,zc,dz):
  sh=zc.shape
  t=zc.permute(1,0,2,3).reshape(sh[1],1,-1)
  if torch.is_tensor(dz) and dz.numel()>1:
   dz=dz.expand_as(zc).permute(1,0,2,3).reshape(sh[1],1,-1)
  lower=self.eb._logits_cumulative(t-.5*dz,True)
  upper=self.eb._logits_cumulative(t+.5*dz,True)
  # log(sigmoid(u) - sigmoid(l)) without subtractive cancellation or clipped gradients.
  ll=F.logsigmoid(upper)+F.logsigmoid(-lower)+torch.log((-torch.expm1(lower-upper)).clamp_min(1e-30))
  return ll.view(sh[1],sh[0],*sh[2:]).permute(1,0,2,3)
 def zlike(self,zc,dz):return self.zlog(zc,dz).exp().clamp_min(1e-9)
 def run(self,q,r,dy=1.,dz=1.,image=True):
  """q and r are quantization indices. Entropy parameters use dequantized contexts."""
  z=r*dz+self.med
  m=self.net;y=q*dy
  if self.name in ('L','A'):
   hyper=wire.hyper_features(m,z)
   mu,sd,corr=m.tca(hyper,y)
   rec=m.g_s(y+.5*corr.tanh()).clamp(0.,1.) if image else None
   scales=self.sbound(sd)/dy
   vals=(q-mu/dy).abs()
  else:
   scales=self.sbound(m.h_s(z)/dy);vals=q.abs()
   rec=m.g_s(y).clamp(0.,1.) if image else None
  u=.5*torch.erfc((vals-.5)*(.5**.5)/scales)
  l=.5*torch.erfc((vals+.5)*(.5**.5)/scales)
  py=self.ybound(u-l)
  ry=-torch.log2(py).flatten(1).sum(1)
  rz=-self.zlog(z,dz).flatten(1).sum(1)/math.log(2.)
  return rec,ry,rz
