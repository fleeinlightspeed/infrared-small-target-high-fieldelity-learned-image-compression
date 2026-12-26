"""DISTS is used solely to evaluate saved reconstructions, never in optimization."""
from score import *
from dists.metric import DISTS
from torchvision.models.vgg import make_layers,cfgs
def network():
 path=HERE/'cache/vgg16-all-features.pt'
 if path.exists() and path.with_suffix('.sha256').exists():
  ref=torch_data(path,path.with_suffix('.sha256').read_text().strip())
 else:
  ck=torch_data(HERE/'cache/vgg16-397923af.pth','397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0')
  ref={k[len('features.'):]:v for k,v in ck.items() if k.startswith('features.')};del ck
  torch.save(ref,path);path.with_suffix('.sha256').write_text(sha(path.read_bytes())+'\n')
 f=make_layers(cfgs['D'])
 f.load_state_dict(ref,strict=True)
 assert sha((HERE/'lib/dists/weights.pt').read_bytes())=='f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218'
 return DISTS(f,True).eval().requires_grad_(False).to(DEVICE)
@torch.no_grad()
def score_many(tags):
 data=Images();d=network();m=None;cache={}
 for tag in tags:
  run=HERE/'runs'/tag
  choice=json.loads((run/'chosen.json').read_text())
  arch=json.loads(next((run/'packets').glob('*_z*.json')).read_text())['config']['arch']
  if not m or arch!=m.name:m=Model(arch);cd=Coder(m)
  rows=[]
  for name,options in choice.items():
   x,_,_=data.read([name])
   for kind,r in options.items():
    key=(name,r['sha'])
    if key not in cache:
     b=(run/'packets'/r['stream']).read_bytes()
     assert sha(b)==key[1]
     _,_,im,_,_=cd.decode(b)
     cache[key]=d(x,im).item()
    rows.append(dict(name=name,kind=kind,sha=r['sha'],dists=cache[key]))
  rows_csv(run/'dists.csv',rows)
  print(tag,{s:round(np.mean([a['dists']for a in rows if a['kind']==s]),6) for s in ['base','raw','cap']},flush=True)
@torch.no_grad()
def check():
 net=network()
 x,_,_=Images().read(['000004.png'])
 print('DISTS self',net(x,x).item())
 assert abs(net(x,x).item())<1e-4
 print('DISTS vs flat',net(x,torch.zeros_like(x)).item())
 if (HERE/'cache/dists_r0.png').exists() and (HERE/'cache/dists_r1.png').exists():
  from dists.metric import prepare_image
  x,y=[prepare_image(Image.open(HERE/f'cache/dists_r{i}.png').convert('RGB')).to(DEVICE) for i in range(2)]
  val=net(x,y).item()
  print('DISTS author reference pair',val)
  assert abs(val-.3347)<.001
if __name__=='__main__':
 if len(sys.argv)==1:check()
 else:score_many(sys.argv[1:])
