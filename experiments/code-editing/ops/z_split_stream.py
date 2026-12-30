"""Fixed signed Z actions with fully differentiable SplitProxy input features."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from torch.nn import functional as F

import z_residual_collect as replay
from z_residual_collect import src, load, save, digest
from reduced_split import SplitProxy
from reduced_texture import highpass
from reduced_delta import delta_features
from template_world import distortion
from response_policy import ResponseActor

DEVICE='cuda'
PILOT=Path('z-pilot-1228/result')
ALIGN=Path('z-align-1228/values')
SPLIT=Path('reduced-1228tex/split/proxy.pt')
PROTOCOL='6a814690da540b73c02331089cfe7d3939d2b6535f0664f998b3a7db7d02c717'
SPLIT_SHA='4e8b324a6139423a8ee20075a09fe26431b602c2a250c4326ca5ddd8eeccabb9'
VALUES_SHA='743f444306b363bd7a671824cdbcc8dab5c27b784b25ab43e3024445e1ec55a2'
HARD_SHA='1b46659e87c1febf8894bcbbac2239dcb9365fd8de90a6459b1581c1dba11f41'


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode')
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    a=p.parse_args()
    a.out=a.dest/a.mode
    assert __debug__ and src.DEVICE==DEVICE
    assert digest(a.dest/'PROTOCOL.md')==PROTOCOL
    assert not (a.out/'manifest.json').exists()
    a.out.mkdir(exist_ok=True)
    return a


def save_json(x,path):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def ready(a,stage):
    assert (a.dest/(stage+'.status')).read_text().strip()=='0'
    p=a.dest/stage/'manifest.json'
    meta=read_json(p)
    assert meta['protocol']==PROTOCOL and meta['stream']==digest(Path(__file__))
    for name,h in meta['outputs'].items():
        assert digest(p.parent/name)==h
    return meta


def model_for(path,training=False):
    state=load(path)
    assert state['kind']=='split'
    model=SplitProxy()
    model.load_state_dict(state['state'])
    model.to(DEVICE).eval().requires_grad_(training)
    model.anchor.requires_grad_(False)
    assert sum(p.numel() for p in model.parameters())==810023
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==(591362 if training else 0)
    return model


def actor_for(path):
    m=ResponseActor()
    m.load_state_dict(load(path))
    return m.eval().requires_grad_(False)


def forbid_synthesis(module,inputs):
    raise RuntimeError('No call to g_s is permitted for this experiment')


def setup(a,fit=False):
    assert digest(PILOT/'raw/plan.json')=='1a97ceba623fd0b451e816bd3f820849ae7b5fda4ae4844e37bd149034a01f07'
    assert digest(PILOT/'fit/digests.json')=='85fdb7c3b5d8c83105f8b03c58e916310e876b20a9731c70d0526d43712f2c85'
    assert digest(Path(replay.__file__))=='0d42c4290af172ea16a6e3de7c255876527bdce4beb40f2a0ea9d1a3deeaee8b'
    prior=Path('z-residual-1228/observations/plan.json')
    assert digest(prior)=='82c69eca42c44ad0652769ae5774d36e1eabe7b93b5c7a89d60fadf0f069fa04'
    plan=read_json(PILOT/'raw/plan.json')
    hashes=read_json(PILOT/'fit/digests.json')
    assert digest(SPLIT)==SPLIT_SHA and digest(a.config)==plan['config_sha']
    assert digest(Path(src.__file__))==plan['code_sha']
    assert plan['gpu']==torch.cuda.get_device_name() and plan['torch']==str(torch.__version__)
    checked=read_json(prior)['source_dependencies']
    checked.update({'reduced_split.py':'c92ec6ff0f5ce328d88a059d7827f32a2d0c5c8d7eab3e1debfbb924cccdd888',
        'reduced_texture.py':'c915ae0d1fe78bf0dc447cc0e0d0b14d26b29a49d8d7a3693af38b3e53ada00b',
        'reduced_latent.py':'1bbba885a015ea2d98775145b39987d2de593dbc43c7f20344108253e5011f75',
        'reduced_proxy.py':'f745a59cc562421ae763434d04c559d447a0f98bcd8b1d324f8fed0ca5d7435a',
        'block_data.py':'b1485b406d734c720d8d91a880047d4f5afcf8d325e2a2db7e1de71a86fd741b'})
    for f,h in checked.items():
        assert digest(src.HERE/'src'/f)==h,f
    job=src.init_jobs()[False]
    assert digest(Path(job['refiner']))==plan['refiner']
    if fit:
        assert digest(a.dest/'values_sha.json')==VALUES_SHA
        assert digest(ALIGN/'plan.json')=='5746722a274700b94d974c10b304b4f7751c702637339710a400e4909acf48ff'
        values=read_json(a.dest/'values_sha.json')
    else:
        values={}
    assert len(set(n for f,n in plan['names']))==24
    meta=dict(mode=a.mode,protocol=PROTOCOL,stream=digest(Path(__file__)),split=SPLIT_SHA,
              dependencies=checked,delta=plan['refiner'],gpu=plan['gpu'],torch=plan['torch'],
              syntheses=0,entropy_coding=0,fold='fit' if fit else 'hold',inputs={},labels={},outputs={})
    model=src.Model('L')
    model.net.eval().requires_grad_(False)
    model.net.g_s.register_forward_pre_hook(forbid_synthesis)
    _,opts,templates=src.load_manifest(a.config,Path.cwd(),'R4')['R4']
    assert opts.spatial and len(templates)==3
    templates[2].eval().requires_grad_(False)
    delta=src.load_delta(job['refiner'],DEVICE).__self__
    return NS(model=model,db=src.train_images(),templates=templates,delta=delta,
              meta=meta,hashes=hashes,plan=plan,values=values,job=job)


@torch.no_grad()
def prepare(c,i):
    fit=c.meta['fold']=='fit'
    assert i in (range(16) if fit else range(16,24))
    file=f'{i:02}.pt'
    assert digest(PILOT/'raw'/file)==c.hashes[file]
    c.meta['inputs'][file]=c.hashes[file]
    raw=load(PILOT/'raw'/file)
    name=raw['name']
    assert [c.meta['fold'],name]==c.plan['names'][i] and raw['fold']==c.meta['fold']
    if fit:
        assert digest(ALIGN/file)==c.values[file]
        c.meta['labels'][file]=c.values[file]
        values=load(ALIGN/file)
        assert values['verified_replay'] and values['name']==name
    image,core,box=c.db.read([name])
    scene=replay.frame(c.model,image,core,box)
    net=c.model.net
    s=scene.state
    q=s.q.clone().contiguous()
    lum=src.luma(image)
    masks=src.regions(s)
    initial_bits=src.bit_count(net,s)
    support=src.pad_support([src.pack_support(lum,masks)])
    frame=NS(name=name,scene=scene,lum=lum,masks=masks,area=masks.sum((2,3)),support=support,
             rows=[],file=file)
    previous=0.
    for t,row in enumerate(raw['rows']):
        assert row['step']==t and row['last']==previous
        if not fit or t in values['rows']:
            u,sd,corr=net.tca(scene.h,q)
            state=s._replace(q=q,mu=u,sigma=sd)
            act=replay.actions(net,state,row,torch.zeros_like(q))
            header=src.block_header(q,act['ids'][0],act['delta'][0])[None]
            bits=src.bit_count(net,state)
            base=torch.equal(q,s.q)
            static=None
            if not base:
                # The first ten channels do not depend on the initial residual.
                f=delta_features(s.q,scene.corr,s.y,lum,torch.zeros_like(lum),q,corr,*c.templates[:2])
                static=f[:,:10].clone()
            rec=NS(t=t,action=act,header=header,bits=bits,spent=bits-initial_bits,base=base,
                   keys=row['keys'],static=static,q=q.clone(),corr=corr,legacy=row['x'],rule=row['rule'])
            if fit:
                assert 'truth' not in row and values['rows'][t].shape==(144,3)
                rec.targets=(previous-values['rows'][t][:,0].double()).float()
                assert rec.targets.max()>1.e-4 and rec.targets.min() < -1.e-4
            frame.rows.append(rec)
        if row['choice']>=0:
            j=row['choice']
            coord,direction=row['zkeys'][j].tolist()
            q.flatten()[coord]+=direction
            previous=float(row['zval'][j,0])
    assert len(frame.rows)==(len(values['rows']) if fit else 16)
    return frame


def one_step(c,f,r,e0,reference=False):
    # No branch on the value of any predicted score. Only q decides base vs edited.
    if r.base:
        err=e0
        var=None
    elif reference:
        anchor=(f.scene.state.q,f.scene.corr,e0)
        err,var=c.delta.estimate(anchor,f.scene,f.lum,r.q,r.corr,c.templates)
    else:
        lum=(f.lum+e0)[:,None]
        hp=[highpass(lum,k) for k in (3,7,15)]
        features=torch.cat([r.static,e0[:,None],*hp,(lum-128)/32,
                            F.avg_pool2d(hp[0].abs(),7,1,3)],dim=1)
        diff,uncertainty=c.delta(features)
        err=(f.lum+e0+diff[:,0]).clamp(0,255)-f.lum
        var=uncertainty[:,0]
    initial=(f.masks*err[:,None].square()).sum((2,3))
    if var is not None:
        initial=torch.cat([initial[:,:3],(err.square()+var).sum().view(1,1)],dim=1)
    grad=src.convolutional_gradient(err,f.masks,c.templates[0])
    act=dict(r.action)
    slopes=-replay.gather(grad,act['ids'][0])*act['delta'][0]
    act['feature']=torch.cat([slopes[None,:,None],act['feature'][:,:,1:]],dim=-1)
    support=f.support._replace(error=err.flatten(1).gather(1,f.support.pixel))
    comp=replay.components(support,act,r.header,c.templates,(f.lum+err).clamp(0,255))
    table=distortion(support,comp)
    table.update(act,initial=initial,area=f.area,base_rate=r.bits[:,None])
    obs=src.observe(table,torch.arange(144,device=DEVICE))
    st=src.begin(obs)._replace(spent=r.spent[:,None])
    x=src.current_features(obs,st,src.static_features(obs),16-r.t)[0,0]
    delta=st.change[0,0].T
    gain=-src.weighted(delta)-.002*delta[:,3]
    price=(0. if r.base else src.price(r.spent))-src.price(r.spent+comp[4][0])
    return x,gain,price


@torch.no_grad()
def hold(a,c,weights,actor):
    frozen=model_for(weights)
    old=actor_for(actor)
    records=[]
    baseline=None
    if a.mode=='swap':
        assert digest(actor)==HARD_SHA
        assert digest(Path(c.job['predictor']))==c.plan['predictor']
        baseline=src.load_proxy(c.job['predictor'],DEVICE)
    gaps=[0.,0.,0.,0.]
    for i in range(16,24):
        frame=prepare(c,i)
        e0=frozen.estimate(frame.scene,c.templates[0])
        if baseline is not None:
            before=baseline(frame.scene,c.templates[0])
        for r in frame.rows:
            x,g,p=one_step(c,frame,r,e0)
            # Check the cached Delta path against the original on the deployment inputs.
            xr,gr,pr=one_step(c,frame,r,e0,True)
            dx=float((xr-x).abs().max())
            dg=float(((gr+pr)-(g+p)).abs().max())
            assert dx<.002 and dg<.003,(frame.name,r.t,dx,dg)
            gaps[0]=max(gaps[0],dx)
            gaps[1]=max(gaps[1],dg)
            if baseline is not None:
                x0,g0,p0=one_step(c,frame,r,before)
                ex=float((x0.cpu()-r.legacy).abs().max())
                er=float(((g0+p0).cpu()+r.rule).abs().max())
                assert ex<.002 and er<.003,(frame.name,r.t,ex,er)
                gaps[2]=max(gaps[2],ex)
                gaps[3]=max(gaps[3],er)
            def choose(z):
                return int(old(z.cpu()[None],torch.ones(1,144,dtype=torch.bool))[0].argmax())
            idx=choose(xr)
            assert idx==choose(x)
            if baseline is not None:
                assert choose(x0)==choose(r.legacy)
            assert x.shape==(144,28) and torch.isfinite(xr).all() and torch.isfinite(gr+pr).all()
            records.append(dict(name=frame.name,step=r.t+1,keys=r.keys,x=xr.cpu(),
                                gain=gr.cpu(),price=pr.cpu(),choice=idx))
        print(frame.name,len(records),'states, maximum feature/score gaps',gaps,flush=True)
    assert len(records)==128
    save(records,a.out/'hold.pt')
    c.meta.update(states=len(records),actor=digest(actor),estimator=digest(weights),
                  outputs={'hold.pt':digest(a.out/'hold.pt')},gaps=gaps)
    save_json(c.meta,a.out/'manifest.json')
    print('PASS',a.mode,'128 states, 18432 cached actions, 0 synthesis, 0 coding')


def main():
    a=arguments()
    if a.mode=='swap':
        weights,actor=SPLIT,a.dest/'hard.pt'
    else:
        assert a.mode=='evaluate'
        ready(a,'control')
        ready(a,'joint')
        weights,actor=a.dest/'joint/split.pt',a.dest/'joint/actor.pt'
    c=setup(a)
    hold(a,c,weights,actor)


if __name__=='__main__':
    main()
