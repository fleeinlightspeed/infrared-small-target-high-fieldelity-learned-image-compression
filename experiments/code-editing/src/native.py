"""Native 512-pixel IRSTD-1K bitstream production. No ground truth in this module."""
from shared_pair import Shared
from search import Candidate,luma as gray
from pack_run import *
from native_hints import names,NativeData
from fit import run as optimize,store_numpy
from score import select
from argparse import Namespace
from losses import Features
import anchor_a

DIMS=(512,512)
def read_a():
    if os.getenv('CE_A_CKPT'):
        ck=torch_data(Path(os.environ['CE_A_CKPT']),anchor_a.SOURCE)
        assert ck['config']['group']=='A'
    else:
        path=HERE/'cache/A.pt'
        if not path.exists():path=HERE.parent/'night-study/weights/A.pt'
        ck=torch_data(path,anchor_a.INFERENCE)
        assert ck['group']=='A'
    assert ck['epoch']==100 and anchor_a.id_of(ck['model'])==anchor_a.MODEL
    net=FrequencyAwareTransFormer()
    net.load_state_dict(ck['model'],strict=True)
    net.eval().requires_grad_(False).to(DEVICE)
    net.entropy_bottleneck.update(force=True)
    return net

class NativeCoder(Coder):
    """Same FLX1/CEL1 payload. Both dimensions in the fixed header must be 512."""
    @torch.no_grad()
    def encode(self,q,r,dy=1.,idx=0,explicit=False):
        assert self.m.name=='L' and q.shape[-2:]==(32,32) and r.shape[-2:]==(8,8)
        frame=super().encode(q,r,dy,idx,explicit)
        off=4+(DS.size if frame[:4]==b'CEL1'else 0)
        assert struct.unpack_from('>4I',frame,off)==(256,256,8,8)
        return frame[:off]+struct.pack('>2I',*DIMS)+frame[off+8:]

    @torch.no_grad()
    def decode(self,frame):
        dy,idx=1.,0
        magic=frame[:4];n=self.net
        if magic not in (b'FLX1',b'CEL1'):raise ValueError(magic)
        if magic==b'CEL1':
            dy,idx=DS.unpack_from(frame,4)
            if not(.04<=dy<=8. and -3<=idx<=3):raise ValueError('step')
            frame=frame[:4]+frame[4+DS.size:]
        hw,sh,head,zb,yb=wire.frame_unpack(b'FLX1'+frame[4:])
        assert hw==DIMS and sh==(8,8)
        z,r=self.zdecode(zb,idx,sh)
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
        im=n.g_s(q*dy+.5*correction.tanh()).clamp(0.,1.)
        assert im.shape[-2:]==DIMS
        return q,r,im,dy,idx

class Large(Shared):
    def pack(self,q):
        frame,recovered,_=wire.encode(Candidate(self.net,q,self.z),self.x,DIMS,MODE,self.scratch)
        assert torch.equal(q,recovered)
        return frame

    @torch.no_grad()
    def details(self,q):
        if len(q)>4:
            return tuple(torch.cat(x) for x in zip(*(self.details(z)for z in q.split(4))))
        self.n+=len(q)
        mu,sigma,corr=self.net.tca(self.h.expand(len(q),-1,-1,-1),q)
        rec=self.net.g_s(q+.5*corr.tanh()).clamp(0.,1.)
        err=gray(rec)-self.gray
        sse=err.square()
        bits=-self.net._likelihood(q,sigma,mu).clamp_min(1./65536).log2()
        live=(q!=0).reshape(len(q),-1,256).any(2)
        flag=4.*live.reshape(len(q),-1,4).any(2).sum(1)
        rate=(bits.reshape(len(q),-1,256).sum(-1)*live).sum(1)+flag
        return (sse*self.weights).sum((1,2)),sse.sum((1,2)),rate,(sse*self.core).sum((1,2)),err

    def measure(self,q):
        return self.details(q)[:4]

def folder(split,kind):
    return HERE/'runs'/('Native_'+split+'_'+kind)

def store_file(path,blob):
    if path.exists():assert path.read_bytes()==blob
    else:
        tmp=path.with_suffix('.tmp');tmp.write_bytes(blob);tmp.replace(path)

@torch.no_grad()
def integers(m,a,cd,db,name,split):
    p=folder(split,'search');p.mkdir(exist_ok=True)
    stem=name[:-4];meta=p/(stem+'.json')
    if meta.exists():
        assert json.loads(meta.read_text())['split']==split
        return
    x,c,b=db.read([name])
    items={}
    def keep(group,frame,pred,trace=None,elapsed=None):
        file=stem+'_'+group+'.bin';store_file(p/file,frame)
        items[group]=dict(sha=sha(frame),stream=file,size=len(frame),trace=trace,elapsed=elapsed,**pred)
    f,q,_=wire.encode(a,x,DIMS,MODE,cd.tmp)
    q1,img,_=wire.decode(a,f,MODE,cd.tmp)
    assert q.equal(q1) and img.shape[-2:]==DIMS
    keep('A',f,score_prediction(x,c,b,img))
    y,z=m.enc(x,b)
    q,r=y.round(),z.round()
    before,im=cd.checked(q,r)
    base=score_prediction(x,c,b,im)
    keep('L',before,base)
    indices={'L':q,'hyper':r}
    for key,heads in [('Z',(16,8,0)),('Pair',(12,6,6))]:
        t=now()
        solver=Large(m.net,x,b,c.bool(),cd.tmp)
        assert before==solver.frame
        for steps,elapsed,(trial,cand,tr) in solver.generate(t,target=heads[0],saving=heads[1],paired=heads[2]):
            group=key+str(steps)
            saved,recon=cd.checked(cand,r)
            assert len(saved)<=len(before)and trial==saved
            pred=score_prediction(x,c,b,recon)
            assert tr['tries']<=12 and pred['all_sse']<=1.01*base['all_sse']
            if pred['score']>base['score']:
                saved=before;cand=q
                tr['post_decode_fallback']=True
                pred=base
            keep(group,saved,pred,tr,elapsed)
            indices[group]=cand
            if split=='train':
                verify=Large(m.net,x,b,c.bool(),cd.tmp)
                ref,qref,note=(verify.run(steps,16,.30,.002,0) if key=='Z'else verify.solve(steps,*heads))
                assert trial==ref and tr['tries']==note['tries'] and tr['edits']==note['edits']
                print('independent',name,group,'matched',sha(ref),flush=True)
        assert items[key+'16']['trace']['trajectory']==items[key+'32']['trace']['trajectory'][:16]
    index=p/(stem+'.npz')
    assert all(v.abs().max()<32767 for v in indices.values())
    store_numpy(index,**{k:v[0].short().cpu().numpy()for k,v in indices.items()})
    rec=dict(name=name,split=split,arch='L',device=DEVICE,deterministic=torch.are_deterministic_algorithms_enabled(),
             core=int(c.sum()),box=int(b.sum()),file_sha=sha(index.read_bytes()),choices=items)
    save_text(meta,rec)
    print('native search',name,[(k,d['size'])for k,d in items.items()],flush=True)

def papers(m,cd,db,name,split,features):
    for kind in ('gao','li02'):
        p=folder(split,kind)
        cfg=Namespace(arch='L',tag=p.name,method='gao'if kind=='gao'else 'li',mask='pred',steps=100,
            start=0,n=1,batch=1,split=split,lr=.005,lam=0.,log=100,save='1,5,10,25,50,75,100',grid='0',
            high=40.,low=.25,rate_every=1,lock=False,fixed=False)
        if kind=='li02':cfg.li_bg=.2;cfg.high=8.;cfg.low=.05
        f=p/(name[:-4]+'_z+0.json');check=p/'packets'/f.name
        if not check.exists():
            optimize(m,db,[name],cfg,0,features)
            pack_one(m,cd,db,f,[],True)
        record=json.loads(check.read_text())
        assert record['config']==vars(cfg)
        choices=select([(check,record)])
        assert choices['cap']['size']<=choices['base']['size']
        save_text(p/(name[:-4]+'_selection.json'),choices)
    print('native papers',name,'7+7 trials verified',flush=True)

def stage(mode,split,start,n):
    assert torch.are_deterministic_algorithms_enabled()
    db=NativeData()
    m=Model('L');cd=NativeCoder(m)
    a=read_a()if mode in ('search','both')else None
    fe=Features().to(DEVICE)if mode in ('papers','both')else None
    seq=names(split)[start:start+n]
    assert len(seq)==n
    for i,name in enumerate(seq):
        begin=now()
        if a is not None:integers(m,a,cd,db,name,split)
        if fe is not None:papers(m,cd,db,name,split,fe)
        print('pair complete',i+1,'/',n,name,'wall',round(now()-begin,2),'peak MB',
            int(torch.cuda.max_memory_allocated()/2**20)if DEVICE=='cuda'else 0,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['search','papers','both'],required=True)
    parser.add_argument('--split',choices=['test','train'],required=True)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--n',type=int,required=True)
    stage(**vars(parser.parse_args()))
