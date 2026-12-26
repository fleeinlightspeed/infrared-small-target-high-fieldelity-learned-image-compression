"""Li et al., VCIP 2024, II-C. Feature and normalization choices are explicit."""
from base import *
from torch import nn
class Features(nn.Module):
 def __init__(self):
  super().__init__()
  from torchvision.models.vgg import make_layers,cfgs
  # ImageNet VGG16 weights, relu2_2, relu3_3, relu4_3. No classifier layers are evaluated.
  self.layers=make_layers(cfgs['D'])[:23]
  path=HERE/'cache/vgg16-features.pt'
  if path.is_file() and (HERE/'cache/vgg16-features.sha256').is_file():
   ck=torch_data(path,(HERE/'cache/vgg16-features.sha256').read_text().strip())
  elif (HERE/'cache/vgg16-all-features.pt').is_file() and (HERE/'cache/vgg16-all-features.sha256').is_file():
   d=torch_data(HERE/'cache/vgg16-all-features.pt',(HERE/'cache/vgg16-all-features.sha256').read_text().strip())
   ck={k:d[k] for k in self.layers.state_dict()};del d
  else:
   d=torch_data(HERE/'cache/vgg16-397923af.pth','397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0')
   ck={k:d['features.'+k] for k in self.layers.state_dict()};del d
   torch.save(ck,path)
   (HERE/'cache/vgg16-features.sha256').write_text(sha(path.read_bytes())+'\n')
  self.layers.load_state_dict(ck,strict=True)
  self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
  self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
  self.eval().requires_grad_(False)
 def forward(self,x):
  u=(x-self.mean)/self.std
  out=[]
  for i,layer in enumerate(self.layers):
   u=layer(u)
   if i in (8,15,22):out.append(u)
  return out
def gram16(f):
 n,c,h,w=f.shape
 assert h%16==0 and w%16==0
 patches=f.reshape(n,c,h//16,16,w//16,16).permute(0,2,4,1,3,5).reshape(-1,c,256)
 return torch.bmm(patches,patches.transpose(1,2)).reshape(n,h//16,w//16,c,c)/(256*c)
def components(img,orig,w):
 return (((img-orig).square()+1e-6).sqrt()*w).mean((1,2,3))
class Semantic:
 def __init__(self,fe,x,w,args):
  self.fe=fe;self.x=x;self.args=args
  # The common protocol uses 25:1. Paper Fig.4 variants use foreground 1 and
  # explicitly specified background. Preserve the original 25:1 code path.
  if getattr(args,'matched',False):
   self.w=w*501.
  elif hasattr(args,'li_bg'):
   assert args.li_bg in (0.,.2,1.)
   self.w=torch.where(w>.5,1.,args.li_bg)
  else:
   self.w=w/.04
  with torch.no_grad():
   self.a=self.fe(x)
   self.g=[gram16(t)for t in self.a]
   self.maps=[F.adaptive_avg_pool2d(self.w,t.shape[-2:])for t in self.a]
   self.patches=[F.avg_pool2d(u,16,16)[:,0]for u in self.maps]
 def parts(self,im):
  char=components(im,self.x,self.w)
  per=0.;style=0.
  for j,f in enumerate(self.fe(im)):
   per=per+((f-self.a[j]).square()*self.maps[j]).mean((1,2,3))
   dgram=gram16(f)-self.g[j]
   style=style+(dgram.square().mean((-1,-2))*self.patches[j]).mean((1,2))
  return char,per/len(self.a),style/len(self.a)
 def __call__(self,im):
  char,per,style=self.parts(im)
  return 10*char+per+80*style
