"""Small, independent 256x256 Q encoder/decoder using model-only checkpoints."""
import argparse,json,sys,tempfile
from pathlib import Path
import torch,numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
# In the portable release, refine sits next to rate_pq under experiments/.
from search import Search,wire,MODE,Decoder,expand,find_objects,label,luma,F
from balance import Balance
from fast import Joint
from evaluate import Encoder
from models.flic import FrequencyAwareTransFormer
from modulation import augment
def build(p):
    w=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    assert w['epoch']==100 and w['group'] in ('A','Q','R','S','L')
    net=FrequencyAwareTransFormer()
    if w['group']!='A':augment(net,'O')
    net.load_state_dict(w['model'],strict=True)
    net=net.eval().requires_grad_(False).cuda()
    net.entropy_bottleneck.update(force=True)
    return net
def detect(p,x):
    sys.path.insert(0,str(HERE.parent/'sft_acdef'))
    from MSHNet import MSHNet
    det=MSHNet(3)
    det.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'),strict=True)
    det.eval()
    y=x.cpu()
    y=(y-y.new_tensor([.485,.456,.406])[None,:,None,None])/y.new_tensor([.229,.224,.225])[None,:,None,None]
    prob=F.interpolate(det(y,True)[1],size=(256,256),mode='bilinear',align_corners=False).sigmoid()
    core=prob>.5
    roi=torch.zeros_like(prob)
    lab,n=label(core[0,0].numpy(),np.ones((3,3)))
    for y,xs in find_objects(lab):roi[:,:,expand(y),expand(xs)]=1
    return roi.cuda(),core.cuda()
@torch.no_grad()
def main(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net=build(args.weights)
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)/'stream'
        if args.action=='encode':
            if not args.detector:raise ValueError('Pass --detector with the released MSHNet state dictionary')
            with Image.open(args.input) as im:
                if im.size!=(256,256):raise ValueError('Expected a 256x256 source')
                x=torch.from_numpy(np.array(im.convert('RGB'))).permute(2,0,1)[None].float().cuda()/255.
            box,core=detect(args.detector,x)
            typ,n,k={'base':(Search,0,16),'V':(Search,1,16),'T':(Search,8,16),'X':(Balance,16,16),'Fast':(Joint,1,24)}[args.method]
            if n:
                f,q,stats=typ(net,x,box,core,tmp).run(n,k,.30,.002,0)
            else:
                f,q,_=wire.encode(Encoder(net,box),x,(256,256),MODE,tmp)
                stats=dict(base=len(f),delta=0)
            rec,_,_=wire.decode(Decoder(net,f),f,MODE,tmp)
            assert torch.equal(rec,q) and len(f)<=stats['base']
            args.output.write_bytes(f)
            print(json.dumps(dict(method=args.method,bytes=len(f),sha256=wire.digest(f),**stats)))
        else:
            f=args.input.read_bytes()
            hw,shape,_,_,_=wire.frame_unpack(f)
            if hw!=(256,256) or shape!=(4,4):raise ValueError('Expected a compatible 256x256 FLX1 packet')
            _,im,_=wire.decode(Decoder(net,f),f,MODE,tmp)
            y=luma(im)[0].cpu().numpy()
            if args.output.suffix=='.npy':np.save(args.output,y)
            else:Image.fromarray(np.rint(y).clip(0,255).astype(np.uint8)).save(args.output)
            print('decoded',wire.digest(f),args.output.suffix)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['encode','decode'])
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--detector',type=Path)
    p.add_argument('--method',choices=['base','V','T','X','Fast'],default='X')
    main(p.parse_args())
