"""Three noniterative controls with unmodified A syntax. No GT, resampling or line search."""
from pack_run import *
from fit import store_numpy
from direct_a import memory_bound,same_anchor

METHODS=('Sharp','Feed','Unit')
def synth(m,q,r):
    h=wire.hyper_features(m.net,r+m.med)
    _,_,corr=m.net.tca(h,q)
    return m.net.g_s(q+.5*corr.tanh()).clamp(0.,1.)

@torch.no_grad()
def indices(m,x,b):
    y,z=m.enc(x,b)
    return y.round(),z.round()

@torch.no_grad()
def edit(m,x,c,b,kind):
    """Produce a single (y,z) pair. No reference or guard packet is needed."""
    assert m.name=='A' and not hasattr(m.net,'sft')
    assert kind in METHODS and len(x)==1
    if not c.any():return indices(m,x,b)
    if kind=='Sharp':
        smooth=F.avg_pool2d(F.pad(x,(1,1,1,1),mode='reflect'),3,1)
        return indices(m,(x+.25*c*(x-smooth)).clamp(0.,1.),b)
    q,r=indices(m,x,b)
    if kind=='Feed':
        rec=synth(m,q,r)
        return indices(m,(x+c*(x-rec)).clamp(0.,1.),b)
    with torch.enable_grad():
        v=q.detach().requires_grad_(True)
        err=(luma(synth(m,v,r))-luma(x)).square()
        g,=torch.autograd.grad((c*err).sum(),v)
    allowed=q.ne(0).any(dim=(2,3),keepdim=True)
    assert torch.isfinite(g).all()
    active=(g*allowed).flatten()
    j=active.abs().argmax()
    q1=q.contiguous().clone()
    q1.flatten()[j]-=active[j].sign()
    assert (q1-q).abs().sum()==active[j].sign().abs() and (q1*(~allowed)).count_nonzero()==0
    return q1,r

def group(split,kind):
    return ('Aone'if split=='test'else 'TryOne')+'_'+kind

@torch.no_grad()
def task(split,start,n):
    if DEVICE=='cuda':memory_bound()
    assert torch.are_deterministic_algorithms_enabled()
    db=Images();m=Model('A');cd=Coder(m)
    seq=(HERE/'inputs'/(split+'.txt')).read_text().splitlines()[start:start+n]
    assert len(seq)==n and n>0
    for j,name in enumerate(seq):
        begin=now()
        key=name[:-4];f=key+'_z+0.json'
        x,c,b=db.read([name])
        q0,r0=indices(m,x,b)
        raw,base=check_base(m,cd,x,c,b)
        if split=='test':assert raw==(HERE/'runs/originalA/packets'/(key+'.bin')).read_bytes()
        else:
            ref,orig,_=wire.encode(m.net,x,(256,256),MODE,cd.tmp)
            assert raw==ref and q0.equal(orig)
            for k in METHODS:
                qt,rt=edit(m,x,torch.zeros_like(c),torch.zeros_like(b),k)
                assert qt.equal(q0) and rt.equal(r0)
        summary=[]
        for kind in METHODS:
            tag=group(split,kind)
            p=HERE/'runs'/tag;pk=p/'packets';pk.mkdir(exist_ok=True,parents=True)
            cfg=dict(arch='A',method=kind,tag=tag,split=split,steps=1,fixed=True)
            if (pk/f).is_file():
                old=json.loads((pk/f).read_text())
                assert old['config']==cfg and old['base']['sha']==sha(raw)
                continue
            t=now()
            q,r=edit(m,x,c,b,kind)
            elapsed=now()-t
            t=now()
            stream,im=cd.checked(q,r)
            verified=now()-t
            assert stream[:4]==b'FLX1'
            if split=='train':
                check,recon,_=wire.decode(m.net,stream,MODE,cd.tmp)
                assert check.equal(q) and recon.equal(im)
            if not c.any():assert raw==stream
            pred=score_prediction(x,c,b,im)
            code=key+'_z+0_s1'
            for v in (q,r):assert v.short().float().equal(v)
            store_numpy(p/(code+'.npz'),q=q[0].short().cpu().numpy(),r=r[0].short().cpu().numpy(),dy=np.float32(1.),idx=np.int8(0))
            trial=dict(step=1,time=elapsed,sha=sha(stream),stream=code+'.bin',size=len(stream),dy=1.,dz=1.,zidx=0,
                objective=pred['score']-base['score'],packtime=verified,**pred)
            (pk/(key+'_base.bin')).write_bytes(raw)
            (pk/trial['stream']).write_bytes(stream)
            save_text(p/f,dict(config=cfg,name=name,device=DEVICE,deterministic=True,results=[trial],elapsed=elapsed))
            audit=dict(core=int(c.sum()),edits=int((q!=q0).sum()),hyper=int((r!=r0).sum()),trials=1)
            if kind=='Unit':assert audit['edits']<=1 and audit['hyper']==0
            save_text(pk/f,dict(name=name,base=base,trial=[trial],config=cfg,trace=audit))
            summary.append((kind,trial['size'],audit['edits']))
        print('one output',start+j+1,name,len(raw),summary,'wall',round(now()-begin,3),flush=True)
    if split=='test':
        for kind in METHODS:same_anchor(group(split,kind),n,start)
    print('verified',split,n,'images',3*n,'A streams',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=['train','test'],required=True)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--n',type=int,required=True)
    task(**vars(parser.parse_args()))
