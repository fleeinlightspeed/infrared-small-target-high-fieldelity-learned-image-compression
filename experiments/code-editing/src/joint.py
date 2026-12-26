"""Optional project study: budgeted two-coordinate proposals on top of L.

Fixed hyperprior, base decoder and wire protocol. No labels or segmenter training.
The first and last parts of the loop follow balance.Balance.run.
"""
from pack_run import *
from search import luma as luminance
from balance import Balance
from fit import store_numpy

def priority(o,dr,price=.30):
    return o+.075*dr+price*(dr+2).relu()+1.8*(dr-8).relu()

def pair_proxy(changes,weights,d,b,r,current):
    """SSE of e + u_i + u_j, assuming that *changes* in luminance add."""
    u=changes.flatten(1)
    dcur,bcur,rcur=current
    pair_d=d[:,None]+d[None,:]-dcur+2*((u*weights.flatten())@u.T)
    pair_b=b[:,None]+b[None,:]-bcur+2*(u@u.T)
    pair_r=r[:,None]+r[None,:]-rcur
    return pair_d,pair_b,pair_r

class Joint(Balance):
    @torch.no_grad()
    def details(self,q):
        self.n+=len(q)
        mu,sigma,corr=self.net.tca(self.h.expand(len(q),-1,-1,-1),q)
        rec=self.net.g_s(q+.5*corr.tanh()).clamp(0.,1.)
        err=luminance(rec)-self.gray
        squared=err.square()
        roi=(squared*self.weights).sum((1,2))
        full=squared.sum((1,2))
        core=(squared*self.core).sum((1,2))
        bits=-self.net._likelihood(q,sigma,mu).clamp_min(1./65536).log2()
        live=(q!=0).any((2,3))
        flag=4.*live.reshape(len(q),-1,4).any(2).sum(1)
        rate=(bits.sum((2,3))*live).sum(1)+flag
        return roi,full,rate,core,err

    @torch.no_grad()
    def combine(self,q,single,values,base,current,number):
        d,b,r,_,err=values
        d0,b0,r0=base
        dc,bc,rc,ec=current
        pd,pb,pr=pair_proxy(err-ec,self.weights,d,b,r,(dc,bc,rc))
        dr=pr-r0;obj=pd-d0+.002*(pb-b0)
        penalty=priority(obj,dr)+.01*(pb-b0*1.01).relu()
        changes=(single-q).flatten(1)
        ids=changes.abs().argmax(1)
        ids[changes.abs().sum(1)!=1]=-1
        # The two changes must affect different coordinates. Keep one copy of each pair.
        cand=torch.triu((ids[:,None]!=ids[None,:])&(ids[:,None]>=0)&(ids[None,:]>=0),1)
        values=torch.stack([penalty,dr,obj],dim=2).masked_fill(~cand[:,:,None],float('inf')).cpu().numpy()
        valid=np.flatnonzero(np.isfinite(values[:,:,0].ravel()))
        flat=values.reshape(-1,3)
        order=valid[np.argsort(flat[valid,0],kind='stable')].tolist()
        likely=[i for i in order if flat[i,1]<=0]
        short=[i for i in order if flat[i,1]<=-4]
        by_loss=valid[np.argsort(flat[valid,2],kind='stable')].tolist()
        plan=list(dict.fromkeys(order[:2]+likely[:2]+short[:1]+by_loss[:1]+order))[:number]
        assert len(plan)==number
        pairs=torch.tensor(plan,dtype=torch.long,device=q.device)
        left=pairs//len(single);right=pairs%len(single)
        joint=single[left]+single[right]-q
        actual=self.details(joint)
        assert bool(((joint!=q).flatten(1).sum(1)==2).all())
        # Log the quality of the approximation without using it for final acceptance.
        delta_score=actual[0]-pd[left,right]+.002*(actual[1]-pb[left,right])
        approx=torch.stack([delta_score.abs(),(actual[2]-pr[left,right]).abs()]).mean(1).cpu().tolist()
        return joint,actual,approx

    @torch.no_grad()
    def solve(self,steps=16,target=12,saving=6,paired=6):
        q=self.q
        d,b,r,c,err=self.details(q)
        d0,b0,r0,c0=[x.item()for x in (d,b,r,c)]
        current=(d0,b0,r0,err)
        omit=torch.zeros_like(q,dtype=torch.bool)
        pool=[];stall=0;last=0.;trajectory=[];hits=0
        if self.core.any():
            for t in range(steps):
                with torch.enable_grad():
                    v=q.detach().requires_grad_(True)
                    mu,sigma,corr=self.net.tca(self.h,v)
                    rec=self.net.g_s(v+.5*corr.tanh()).clamp(0.,1.)
                    error=(luminance(rec)-self.gray).square()
                    grad,=torch.autograd.grad((error*(self.weights+.002)).sum(),v)
                    self.n+=1
                direct,idx=self.options(q,grad,target,omit)
                omit.flatten()[idx]=True
                save=self.savings(q,grad,mu,sigma,saving)
                cand=torch.cat((direct,save))
                info=self.details(cand);approx=None
                if paired:
                    joint,extra,approx=self.combine(q,cand,info,(d0,b0,r0),current,paired)
                    cand=torch.cat([cand,joint])
                    info=tuple(torch.cat((u,z))for u,z in zip(info,extra))
                d,b,r,c,err=info
                dr=r-r0;obj=d-d0+.002*(b-b0)
                score=priority(obj,dr)
                score.masked_fill_(b>b0*1.01,torch.inf)
                vals=torch.stack((obj,dr,c-c0,b-b0,score),1).cpu().tolist()
                best=min(range(len(vals)),key=lambda j:vals[j][-1])
                choices=[j for j,(o,a,dc,db,sc) in enumerate(vals) if sc<float('inf') and o<0 and a<=12]
                for j in choices:
                    o,a,dc,db,sc=vals[j]
                    pool.append((o+.08*a,a,cand[j:j+1],dc,db,t+1,o,j,hits+int(j>=target+saving)))
                pick=vals[best][-1]<last-1e-4
                trajectory.append(dict(round=t+1,pick=best if pick else -1,searched=len(cand),
                     joint=int(pick and best>=target+saving),admissible=len(choices),proxy_errors=approx))
                if pick:
                    q=cand[best:best+1].clone()
                    current=(d[best].item(),b[best].item(),r[best].item(),err[best:best+1].clone())
                    last=vals[best][-1]
                    hits+=int(best>=target+saving)
                    stall=0
                    omit.zero_()
                else:
                    stall+=1
                    if stall>=3:break
        few=sorted(pool,key=lambda z:z[0])
        order=few[:3]+[v for v in few if v[1]<=0][:4]+[v for v in few if v[1]<=-4][:4]+few[:16]
        used=set();tries=0
        for _,dr,cand,dc,db,t,value,index,joints in order+[(0.,0.,self.q,0.,0.,0,0.,-1,0)]:
            if (value,dr) in used or (t and tries>=12):continue
            used.add((value,dr))
            if t:
                stream=self.pack(cand)
                tries+=1
                if len(stream)>len(self.frame):continue
            else:stream=self.frame
            return stream,cand,dict(base=len(self.frame),delta=len(stream)-len(self.frame),measured=self.n,tries=tries,
                step=t,edits=int((cand!=self.q).sum()),estimated_change=dr,objective_change=value,core0=c0,
                core_change=dc,full0=b0,full_change=db,trajectory=trajectory,index=index,joints=joints)
        raise RuntimeError('No packet returned')

SETTINGS={'Pair16':(16,12,6,6),'Control18':(16,12,6,0),'ControlZ':(16,16,8,0),'LongZ':(32,16,8,0),
          'Sanity':(1,12,6,6)}
@torch.no_grad()
def execute(m,db,cd,name,method,tag,split):
    p=HERE/'runs'/tag;pk=p/'packets';pk.mkdir(parents=True,exist_ok=True)
    stem=name[:-4];file=stem+'_z+0.json'
    steps,a,b,k=SETTINGS[method]
    cfg=dict(arch='L',tag=tag,split=split,method=method,grid='0',steps=steps,fixed=True,target=a,saving=b,paired=k)
    if (pk/file).exists():
        assert json.loads((pk/file).read_text())['config']==cfg
        return
    x,core,box=db.read([name])
    t=now()
    solver=Joint(m.net,x,box,core.bool(),cd.tmp)
    packet,q,stats=solver.solve(*SETTINGS[method])
    seconds=now()-t
    y,z=m.enc(x,box);r=z.round()
    raw,base=check_base(m,cd,x,core,box)
    byt,im=cd.checked(q,r)
    assert solver.frame==raw and byt==packet and len(byt)<=len(raw)
    assert stats['tries']<=12 and stats['measured']==1+sum(v['searched']+1 for v in stats['trajectory'])
    pred=score_prediction(x,core,box,im)
    assert pred['all_sse']<=base['all_sse']*1.01
    # Final comparison on the individually decoded image, including rounding at the boundary.
    if pred['score']>base['score']:
        stats['post_decode_fallback']=True
        byt=raw;q=y.round()
        pred={k:base[k]for k in pred}
    suffix=stem+'_z+0_s'+str(steps)
    store_numpy(p/(suffix+'.npz'),q=q[0].short().cpu().numpy(),r=r[0].short().cpu().numpy(),dy=np.float32(1.),idx=np.int8(0))
    trial=dict(step=steps,time=seconds,sha=sha(byt),stream=suffix+'.bin',size=len(byt),dy=1.,dz=1.,zidx=0,
               objective=pred['score']-base['score'],**pred)
    if method=='ControlZ':
        source='TrainZ' if split=='train' else 'Zlocal'
        earlier=HERE/'runs'/source/'packets'/file
        prior=json.loads(earlier.read_text())
        assert prior['base']['sha']==base['sha'] and prior['trial'][0]['sha']==trial['sha']
    (pk/(stem+'_base.bin')).write_bytes(raw)
    (pk/trial['stream']).write_bytes(byt)
    save_text(p/file,dict(config=cfg,name=name,device=DEVICE,deterministic=torch.are_deterministic_algorithms_enabled(),
                          results=[trial],elapsed=seconds))
    save_text(pk/file,dict(name=name,base=base,trial=[trial],config=cfg,trace=stats))
    print('joint',tag,name,'bytes',len(raw),len(byt),'joints',stats['joints'],'edits',stats['edits'],
          'pred dB',round(10*math.log10(base['score']/trial['score']),4),'sec',round(seconds,2),flush=True)

def study(start,n,split,prefix,methods):
    m=Model('L');db=Images();cd=Coder(m)
    names=(HERE/'inputs'/(split+'.txt')).read_text().splitlines()[start:start+n]
    assert len(names)==n
    for i,name in enumerate(names):
        for key in methods.split(','):
            execute(m,db,cd,name,key,prefix+key,split)
        print('pair complete',i+1,'/',len(names),name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,required=True)
    p.add_argument('--split',choices=['train','test'],default='train')
    p.add_argument('--prefix',required=True);p.add_argument('--methods',default='Pair16')
    study(**vars(p.parse_args()))
