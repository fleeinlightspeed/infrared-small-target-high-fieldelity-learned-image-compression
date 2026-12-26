"""Evaluate the two fixed joint budgets using a common sequence of candidates.

The reference independent runs remain in joint.py and paired_budget.py.  The first 16
rounds never depend on later iterations.  Final sorting, duplicate removal, arithmetic
coding, verification, and post-decode fallback are done independently for each budget.
Use benchmark.py, which runs the solvers separately, for end-to-end timings.
"""
import paired_budget
import os
from joint import *

class Shared(Joint):
    @torch.no_grad()
    def generate(self,begin,*,target=12,saving=6,paired=6):
        assert (target,saving,paired) in ((12,6,6),(16,8,0))
        steps=32
        q=self.q
        # Optional lossless storage of inactive candidates on the host.
        # No change of precision, ordering, sub-batch size or model execution.
        host=q.shape[-2:]==(32,32) and os.getenv('CE_HOST_POOL')=='1'
        if not paired and q.shape[-2:]==(16,16) and os.getenv('CE_Z_POOL')=='1':
            host=True
        d,b,r,c,err=self.details(q)
        d0,b0,r0,c0=[x.item()for x in (d,b,r,c)]
        current=(d0,b0,r0,err)
        omit=torch.zeros_like(q,dtype=torch.bool)
        pool=[];stall=0;last=0.;trajectory=[];hits=0
        if self.core.any():
            for t in range(steps):
                if t==16:prefix_time=now()-begin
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
                bank=cand.cpu() if host and choices else cand
                for j in choices:
                    o,a,dc,db,sc=vals[j]
                    pool.append((o+.08*a,a,bank[j:j+1],dc,db,t+1,o,j,hits+int(j>=target+saving)))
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
        total_time=now()-begin
        if len(trajectory)<=16:
            prefix_time=total_time
        assert self.n==1+25*len(trajectory)
        # The order of the retained candidates is the original insertion order.
        for budget,elapsed in ((16,prefix_time),(32,total_time)):
            subset=[item for item in pool if item[5]<=budget]
            mark=now()
            candidate=self.select(subset,trajectory[:budget],b0,c0)
            yield budget,elapsed+now()-mark,candidate

    def select(self,pool,trajectory,b0,c0):
        few=sorted(pool,key=lambda z:z[0])
        order=few[:3]+[v for v in few if v[1]<=0][:4]+[v for v in few if v[1]<=-4][:4]+few[:16]
        used=set();tries=0
        for _,dr,cand,dc,db,t,value,index,joints in order+[(0.,0.,self.q,0.,0.,0,0.,-1,0)]:
            if (value,dr) in used or (t and tries>=12):continue
            used.add((value,dr))
            if t:
                if cand.device!=self.q.device:cand=cand.to(self.q.device)
                stream=self.pack(cand)
                tries+=1
                if len(stream)>len(self.frame):continue
            else:stream=self.frame
            return stream,cand,dict(base=len(self.frame),delta=len(stream)-len(self.frame),measured=1+25*len(trajectory),tries=tries,
                step=t,edits=int((cand!=self.q).sum()),estimated_change=dr,objective_change=value,core0=c0,
                core_change=dc,full0=b0,full_change=db,trajectory=trajectory,index=index,joints=joints)
        raise RuntimeError('No packet returned')


@torch.no_grad()
def record(m,cd,name,tag,split,steps,solver,seconds,sample,result):
    method='Pair'+str(steps)
    assert SETTINGS[method]==(steps,12,6,6)
    p=HERE/'runs'/tag
    pk=p/'packets'
    pk.mkdir(parents=True,exist_ok=True)
    stem=name[:-4];file=stem+'_z+0.json'
    cfg=dict(arch='L',tag=tag,split=split,method=method,grid='0',steps=steps,fixed=True,target=12,saving=6,paired=6)
    x,core,box=sample
    packet,q,stats=result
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
    (pk/(stem+'_base.bin')).write_bytes(raw)
    (pk/trial['stream']).write_bytes(byt)
    save_text(p/file,dict(config=cfg,name=name,device=DEVICE,deterministic=torch.are_deterministic_algorithms_enabled(),
                          results=[trial],elapsed=seconds,shared_prefix=True))
    save_text(pk/file,dict(name=name,base=base,trial=[trial],config=cfg,trace=stats))
    print('joint',tag,name,'bytes',len(raw),len(byt),'joints',stats['joints'],'edits',stats['edits'],
          'pred dB',round(10*math.log10(base['score']/trial['score']),4),'sec',round(seconds,2),flush=True)


def packet(tag,name):
    return HERE/'runs'/tag/'packets'/(name[:-4]+'_z+0.json')

def compare(name,tag,reference):
    path=packet(tag,name);ref=packet(reference,name)
    a,b=[json.loads(f.read_text()) for f in (path,ref)]
    assert a['trace']==b['trace'] and a['base']['sha']==b['base']['sha'],(tag,name,'trace')
    t,u=a['trial'][0],b['trial'][0]
    assert {k:v for k,v in t.items() if k!='time'}=={k:v for k,v in u.items() if k!='time'}
    assert (path.parent/t['stream']).read_bytes()==(ref.parent/u['stream']).read_bytes()
    with np.load(path.parents[1]/(t['stream'][:-4]+'.npz'))as x,np.load(ref.parents[1]/(u['stream'][:-4]+'.npz'))as y:
        assert all(np.array_equal(x[k],y[k]) for k in ('q','r','idx','dy'))
    print('matched',name,tag,reference,t['sha'],flush=True)

@torch.no_grad()
def run(split,prefix,start,n,against,include_long):
    assert prefix.isalnum() and prefix!=against
    assert torch.are_deterministic_algorithms_enabled()
    names=(HERE/'inputs'/(split+'.txt')).read_text().splitlines()[start:start+n]
    assert len(names)==n
    m=Model('L');db=Images();cd=Coder(m)
    for j,name in enumerate(names):
        if include_long:
            execute(m,db,cd,name,'LongZ',prefix+'LongZ',split)
        if any(not packet(prefix+meth,name).exists()for meth in ('Pair16','Pair32')):
            sample=db.read([name])
            x,core,box=sample
            begin=now()
            solver=Shared(m.net,x,box,core.bool(),cd.tmp)
            for steps,seconds,candidate in solver.generate(begin):
                tag=prefix+'Pair'+str(steps)
                path=packet(tag,name)
                if not path.exists():
                    record(m,cd,name,tag,split,steps,solver,seconds,sample,candidate)
                else:
                    stored=json.loads(path.read_text())
                    assert stored['trace']['trajectory']==candidate[2]['trajectory']
        a,b=[json.loads(packet(prefix+meth,name).read_text())for meth in ('Pair16','Pair32')]
        assert a['base']['sha']==b['base']['sha']
        assert a['trace']['trajectory']==b['trace']['trajectory'][:16]
        assert a['config']['split']==b['config']['split']==split
        if len(a['trace']['trajectory'])<16:
            assert a['trial'][0]['sha']==b['trial'][0]['sha']
        if against:
            for meth in ('Pair16','Pair32'):
                compare(name,prefix+meth,against+meth)
        print('pair complete',j+1,'/',len(names),name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['train','test'],required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--against',default='')
    p.add_argument('--include-long',action='store_true')
    run(**vars(p.parse_args()))
