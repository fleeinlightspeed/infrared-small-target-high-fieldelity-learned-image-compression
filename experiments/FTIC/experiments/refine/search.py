"""Encoder-only discrete search for a single image. Never accepts labels."""
from pathlib import Path
import sys,torch,time,math
import numpy as np
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'rate_pq'
sys.path.insert(0,str(BASE))
from evaluate import wire,MODE,View,Decoder,gray,write_csv
from train import model,sha,get_image,images
from modulation import analyze
from regions import Regions,read,expand,label,find_objects
class Candidate(View):
    def __init__(self,net,y,z):
        super().__init__(net)
        self.y,self.z=y,z
    def g_a(self,x):return self.y
    def h_a(self,y):return self.z

def inputs(paths,split,extra=False):
    boxes=Regions(paths,split,'O').get(device='cpu')
    digest,old=read('cores.z')
    if extra:
        import zlib,json
        h,cores=json.loads(zlib.decompress((HERE/'ensemble.z').read_bytes()))
        assert h==digest and set(cores)==set(old)
    else:cores=old
    maps=[]
    for p,b in zip(paths,boxes):
        m=np.zeros((256,256),bool)
        m.flat[cores[p.name]]=True
        assert np.all(m.flat[old[p.name]])
        roi=torch.zeros_like(b)
        for y,x in find_objects(label(m,np.ones((3,3)))[0]):
            roi[:,expand(y),expand(x)]=1
        if extra:roi=torch.maximum(roi,b)
        else:assert torch.equal(roi,b)
        maps.append((roi[None],torch.from_numpy(m)[None,None]))
    return maps

def load_model(source):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    folder={'Q':'rate_pq','R':'night_rs','S':'night_rs'}[source]
    p=HERE.parent/folder/source/'epoch_100.pt'
    assert sha(p)==p.with_suffix('.sha256').read_text().split()[0]
    ck=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
    assert ck['epoch']==100 and ck['config']['group']==source
    net=model('Q')
    net.load_state_dict(ck['model'],strict=True)
    net.eval().requires_grad_(False)
    net.entropy_bottleneck.update(force=True)
    return net

def luma(x):
    return (.299*x[:,0]+.587*x[:,1]+.114*x[:,2])*255.

class Search:
    def __init__(self,net,x,box,core,scratch):
        self.net=net
        self.x=x
        self.scratch=scratch
        self.y,self.z=analyze(net,x,box)
        self.q=self.y.round()
        self.frame=self.pack(self.q)
        _,shape,_,zstr,_=wire.frame_unpack(self.frame)
        self.zh=net.entropy_bottleneck.decompress([zstr],shape)
        self.h=wire.hyper_features(net,self.zh)
        self.gray=luma(x)
        c=core.float()
        halo=F.max_pool2d(c,3,stride=1,padding=1)
        self.weights=(.8*c+.18*halo+.02*box)[:,0]
        self.core=c[:,0]
        self.adjacent=F.max_pool2d(F.max_pool2d(box,16),3,stride=1,padding=1).bool()
        self.n=0
    def pack(self,q):
        f,y,_=wire.encode(Candidate(self.net,q,self.z),self.x,(256,256),MODE,self.scratch)
        assert torch.equal(y,q)
        return f
    def measure(self,q):
        self.n+=len(q)
        mu,sigma,corr=self.net.tca(self.h.expand(len(q),-1,-1,-1),q)
        rec=self.net.g_s(q+.5*corr.tanh()).clamp(0.,1.)
        err=(luma(rec)-self.gray).square()
        roi=(err*self.weights).sum((1,2))
        full=err.sum((1,2))
        core=(err*self.core).sum((1,2))
        with torch.no_grad():
            # FLX1 skip_local flags enable coding for each active 256-symbol channel.
            bits=-self.net._likelihood(q,sigma,mu).clamp_min(1./65536).log2()
            live=(q!=0).any((2,3))
            flag=4.*live.reshape(len(q),-1,4).any(2).sum(1)
            rate=(bits.sum((2,3))*live).sum(1)+flag
        return roi,full,rate,core
    def options(self,q,grad,k,omit):
        # Compare single +/-1 steps. Prefer active channels and near-rounding ties.
        sign=-grad.sign()
        near=sign*(self.y-q)
        s=grad.abs()*(1.+near.clamp(-.5,.5)*1.5)
        active=(q!=0).any((2,3),keepdim=True)
        scores=torch.where(active,s,s*.40)
        scores.masked_fill_(~self.adjacent | omit,-1)
        scores.masked_fill_(sign==0,-1)
        ids=scores.flatten().topk(k).indices
        cand=q.repeat(k,1,1,1)
        cand.flatten(1)[torch.arange(k,device=q.device),ids]+=sign.flatten()[ids]
        return cand,ids
    @torch.no_grad()
    def run(self,steps=8,k=16,price=.30,full_weight=.002,allow=0):
        q=self.q
        d0,b0,r0,c0=[t.item() for t in self.measure(q)]
        pool=[(0.,0.,self.q,0.,0.,0)]
        omit=torch.zeros_like(q,dtype=torch.bool)
        last=0.
        stalled=0
        if self.core.any():
            for t in range(steps):
                with torch.enable_grad():
                    v=q.detach().requires_grad_(True)
                    d,b,_,_=self.measure(v)
                    grad,=torch.autograd.grad((d+b*full_weight).sum(),v)
                cand,idx=self.options(q,grad,k,omit)
                omit.flatten()[idx]=True
                d,b,r,c=self.measure(cand)
                dr=r-r0
                obj=(d-d0)+full_weight*(b-b0)
                score=obj+.06*dr+price*(dr-allow*8).relu()+2.*(dr-allow*8-8).relu()
                # Keep the best estimated constrained candidate as well as the search state.
                choices=[score.argmin(),torch.where(dr<=.5+allow*8,obj,torch.inf).argmin()]
                for i in choices:
                    if obj[i]<0 and b[i] < 1.01*b0:
                        pool.append((obj[i].item(),dr[i].item(),cand[i:i+1].clone(),(c[i]-c0).item(),(b[i]-b0).item(),t+1))
                i=choices[0].item()
                if score[i].item()<last and b[i]<1.01*b0:
                    q=cand[i:i+1].clone()
                    last=score[i].item()
                    omit.zero_()
                    stalled=0
                else:
                    stalled+=1
                    if stalled>=3:break
        used=set()
        tries=0
        for value,dr,cand,dc,db,t in sorted(pool,key=lambda row:row[0]):
            if (value,dr) in used or (t and (dr>allow*8+12 or tries>=5)):continue
            used.add((value,dr))
            if t:
                f=self.pack(cand)
                tries+=1
                if len(f)>len(self.frame)+allow:continue
            else:f=self.frame
            return f,cand,dict(base=len(self.frame),delta=len(f)-len(self.frame),measured=self.n,tries=tries,
                step=t,edits=int((cand!=self.q).sum()),estimated_change=dr,objective_change=value,core0=c0,
                core_change=dc,full0=b0,full_change=db)
        raise RuntimeError('fallback missing')
