"""Project ablation of the support and rate switch. All choices are prediction-only."""
from pack_run import *
from fit import sga,seed_for,store_numpy
from argparse import Namespace
from torch.nn.functional import max_pool2d

def relaxation(residual,tau,gen,mode):
    if mode=='ste':
        return residual.detach().round()+(residual-residual.detach())
    return sga(residual,tau,gen)

def trial(m,db,name,cfg):
    path=HERE/'runs'/cfg.tag/(name[:-4]+'_z+0.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        old=json.loads(path.read_text())
        assert cfg.__dict__==old['config'] and old['name']==name
        return path
    x,c,b=db.read([name])
    start=now();N=256*256
    with torch.no_grad():
        y,z=m.enc(x,b)
        q0=y.round();r=z.round()
        h=wire.hyper_features(m.net,r+m.med)
        active=q0.ne(0).any((2,3),keepdim=True)
        near=max_pool2d(max_pool2d(b,16),3,1,1)>0
        keep=active.expand_as(y) if cfg.whole else (active&near)
        weight=.8*c+.18*max_pool2d(c,3,1,1)+.02*b+.002
        gray=luma(x)
        hyper_cost=-m.zlog(r+m.med,1.).sum()/math.log(2.)
        def rate_and_dist(q,distortion=True):
            mu,scales,corr=m.net.tca(h,q)
            value=(q-mu).abs()
            p=m.sbound(scales)
            upper=.5*torch.erfc((value-.5)*(.5**.5)/p)
            lower=.5*torch.erfc((value+.5)*(.5**.5)/p)
            rate=(-m.ybound(upper-lower).log2()*active).sum()
            if not distortion:return rate
            rec=m.net.g_s(q+.5*corr.tanh()).clamp(0.,1.)
            return rate,((luma(rec)-gray).square()*weight).sum()
        ycost,baseline=rate_and_dist(q0)
        support=int(keep.sum())
        print(cfg.tag,name,'support',support,'/',y.numel(),'rate before',float(ycost),flush=True)
        assert support>0 and float(baseline)>0
        init=(y-q0)*cfg.init
    delta=init.detach().requires_grad_()
    opt=torch.optim.Adam([delta],lr=cfg.lr,foreach=False)
    seed=seed_for(name)
    g=torch.Generator(device=DEVICE).manual_seed(seed)
    history=[];stops=set(map(int,cfg.save.split(',')))|{cfg.steps}
    soft=cfg.estimator=='sga'
    t0=now()
    for i in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        tau=.5*math.exp(-max(0,i-25)*.018)
        q=q0+keep*relaxation(delta,tau,g,cfg.estimator)
        ry,ssd=rate_and_dist(q)
        if cfg.switch:
            with torch.no_grad():
                rate=rate_and_dist(q0+keep*delta.round(),False) if soft else ry.detach()
                price=torch.where(rate>ycost,cfg.high,cfg.low)
        else:price=1.
        # Luma SSE in 8-bit units. The background coefficient equals .013.
        objective=(price*(ry-ycost)+cfg.lam*ssd)/N
        objective.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-.999,.999)
            if i+1 in stops:
                hard=q0+keep*delta.round()
                assert hard.masked_select(~keep).equal(q0.masked_select(~keep))
                bh,score=rate_and_dist(hard)
                by,bz,base,dist,start_score,loss=map(float,(bh,hyper_cost,ycost,score,baseline,objective))
                assert all(map(math.isfinite,[by,bz,base,dist,start_score,loss]))
                a=dict(step=i+1,tau=tau,soft=loss,dy=1.,dz=1.,zidx=0,est_y=by,est_z=bz,base_bits=base+bz,
                  dist=dist/N,objective=((by-base)+cfg.lam*dist)/N,weight_score=dist,start_score=start_score,
                  time=now()-t0,y_changes=int(hard.ne(q0).sum()))
                history.append(a)
                store_numpy(path.parent/(path.stem+f'_s{i+1}.npz'),q=hard[0].short().cpu().numpy(),
                    r=r[0].short().cpu().numpy(),dy=np.float32(1.),idx=np.int8(0))
    save_text(path,dict(config=vars(cfg),name=name,seed=seed,batch=[name],support=support,device=DEVICE,
                     deterministic=torch.are_deterministic_algorithms_enabled(),cuda_graph=False,
                     results=history,elapsed=now()-start))
    return path

def run(options):
    m=Model('L');db=Images();cd=Coder(m)
    split=options.split
    names=(HERE/'inputs'/(split+'.txt')).read_text().splitlines()[options.start:options.start+options.n]
    assert len(names)==options.n
    for i,n in enumerate(names):
        for method in options.groups.split(','):
            assert method in ('Whole','Local','Switch','STE')
            tag=options.prefix+'_'+method
            cfg=Namespace(arch='L',tag=tag,method='project',steps=options.steps,grid='0',split=split,fixed=True,
                whole=method=='Whole',switch=method!='Local',estimator='ste' if method=='STE' else 'sga',
                lam=.013*501,save=options.save,high=4.,low=.5,lr=options.lr,init=options.init)
            path=trial(m,db,n,cfg)
            fn=path.parent/'packets'/path.name
            if not fn.exists():pack_one(m,cd,db,path,[],True)
            info=json.loads(fn.read_text())
            assert info['config']==vars(cfg)
            base=info['base']
            feasible=[r for r in info['trial'] if r['size']<=base['size'] and r['all_sse']<=1.01*base['all_sse']]
            winner=min([base]+feasible,key=lambda f:(f['score'],f['size']))
            print('accepted',tag,n,winner.get('step',0),winner['size']-base['size'],
                round(10*math.log10(base['score']/winner['score']),4),'weighted dB',flush=True)
        print('pair complete',i+1,'/',len(names),n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prefix',required=True)
    p.add_argument('--groups',default='Whole,Local,Switch,STE')
    p.add_argument('--split',default='train',choices=['train','test'])
    p.add_argument('--n',type=int,default=1)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--lr',type=float,default=.02)
    p.add_argument('--init',type=float,default=1.)
    p.add_argument('--save',default='1,5,10,25,50,75,100')
    run(p.parse_args())
