"""Paired evaluation using the project's FLX1 codec. Decoder receives no maps."""
import csv,sys,json,torch,hashlib,os
from pathlib import Path
import numpy as np
from scipy.ndimage import label,find_objects
from train import HERE,ROOT,model,images,get_gt,get_image,sha
from regions import Regions
from modulation import analyze,synthesize
sys.path.insert(0,str(ROOT/'reports/flic_mechanism_11_12/instance/codec'))
import run as wire

MODE='skip_local'

class View:
    def __init__(self,net):
        self.net=net
    def __getattr__(self,key):
        return getattr(self.net,key)

class Encoder(View):
    def __init__(self,net,roi):
        super().__init__(net)
        self.roi=roi
    def g_a(self,x):
        y,self.z=analyze(self.net,x,self.roi)
        return y
    def h_a(self,y):
        return self.z

class Decoder(View):
    def __init__(self,net,frame):
        super().__init__(net)
        _,shape,_,payload,_=wire.frame_unpack(frame)
        self.zhat=net.entropy_bottleneck.decompress([payload],shape)
    def g_s(self,yhat):
        return synthesize(self.net,yhat,self.zhat)

def write_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def gray(t):
    return (t[0]*t.new_tensor([.299,.587,.114])[:,None,None]).sum(0).double().cpu().numpy()*255.

def evaluate(g,epoch,diagnostic=False):
    assert g in ('P','Q')
    split='train' if diagnostic else 'test'
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net=model(g)
    folder=HERE/g
    out=folder/('check' if diagnostic else 'eval_%03d'%epoch)
    out.mkdir(exist_ok=True)
    if epoch:
        path=folder/f'epoch_{epoch:03}.pt'
        assert sha(path)==path.with_suffix('.sha256').read_text().split()[0]
        ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
        assert ck['epoch']==epoch and ck['config']['group']==g
        from train import LAMBDAS
        assert ck['config']['lambda_bg']==LAMBDAS[g] and ck['config']['strength']==1.
        assert ck['config']['reference']==sha(HERE/'teacher.pt')
        net.load_state_dict(ck['model'],strict=True)
        del ck
    net.eval()
    net.entropy_bottleneck.update(force=True)
    paths=images(split)
    region=Regions(paths,split,'O').get(device='cpu')
    if diagnostic:
        paths=paths[:2]
    rows=[]
    objects=[]
    temp=out/f'wire-{os.getpid()}.bin'
    for i,p in enumerate(paths):
        with torch.no_grad():
            im=get_image(p)[None].float().cuda()/255
            roi=region[i:i+1].float().cuda()
            frame,target,_=wire.encode(Encoder(net,roi),im,(256,256),MODE,temp)
            packet=out/(p.stem+'.flx')
            packet.write_bytes(frame)
            frame=packet.read_bytes()
            recovered,xhat,_=wire.decode(Decoder(net,frame),frame,MODE,temp)
            assert torch.equal(recovered,target),p.name
            if i<2:
                expected=net(im,roi)['x_hat'].clamp(0,1)
                diff=float((expected-xhat).abs().max())
                print('forward-decode max abs',diff,flush=True)
                assert diff<2e-4
            _,_,head,z,y=wire.frame_unpack(frame)
            err=(gray(im)-gray(xhat))**2
        mask=get_gt(p)[0].numpy()
        labels,n=label(mask,np.ones((3,3)))
        assert n>0 and np.isfinite(err).all()
        rows.append(dict(group=g,name=p.name,bytes=len(frame),header=len(head)+wire.FRAME.size,
                         y=len(y),z=len(z),target_px=int(mask.sum()),target_sse=err[mask].sum(),
                         bg_sse=err[~mask].sum(),sha=hashlib.sha256(frame).hexdigest()))
        for j,sl in enumerate(find_objects(labels),1):
            picked=labels[sl]==j
            objects.append(dict(group=g,name=p.name,object=j,pixels=int(picked.sum()),mse=err[sl][picked].mean()))
        if (i+1)%100==0: print(g,i+1,flush=True)
    temp.unlink(missing_ok=True)
    write_csv(out/'objects.csv',objects)
    write_csv(out/'images.csv',rows)
    print('verified',g,epoch,len(rows),len(objects),sum(r['bytes'] for r in rows),flush=True)

if __name__=='__main__':
    evaluate(sys.argv[1],int(sys.argv[2]),'--check' in sys.argv)
