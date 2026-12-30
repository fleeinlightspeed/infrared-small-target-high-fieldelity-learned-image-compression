"""Frozen A/B/C on cached Z parents. Run only at the private data root."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import z_residual_collect as replay
from z_residual_collect import src, load, save, digest, cpu
from response_policy import ResponseActor

PROTOCOL = '6824237377d3a67a29f6d12151c3cea071d6f1569a0d53c656d8ab7668996b37'
STUDENT = '1b46659e87c1febf8894bcbbac2239dcb9365fd8de90a6459b1581c1dba11f41'
PILOT = Path('z-pilot-1228/result')
OLD = Path('z-residual-1228')
PRIOR = '82c69eca42c44ad0652769ae5774d36e1eabe7b93b5c7a89d60fadf0f069fa04'
K, STEPS = 144,16

def read(p):
    return json.loads(p.read_text())

def forbid(*_):
    raise RuntimeError('Synthesis forbidden: use cached reference residuals only')

def setup(a):
    assert __debug__ and src.DEVICE=='cuda'
    assert digest(a.dest/'PROTOCOL.md')==PROTOCOL
    assert digest(OLD/'observations/plan.json')==PRIOR
    prior=read(OLD/'observations/plan.json')
    assert digest(Path(replay.__file__))==prior['source']
    assert digest(PILOT/'raw/plan.json')==prior['pilot_plan']
    plan=read(PILOT/'raw/plan.json')
    assert digest(Path(src.__file__))==plan['code_sha']
    assert not plan['full_cap'] and digest(a.config)==plan['config_sha']
    assert plan['gpu']==torch.cuda.get_device_name() and plan['torch']==str(torch.__version__)
    checked=prior['source_dependencies'].copy()
    checked.update({
        'reduced_gain.py':'387e1f134b5c7252652b6b1a7ea440ff2f17d97b9a69718a4cabaddc99f076fd',
        'reduced_texture.py':'c915ae0d1fe78bf0dc447cc0e0d0b14d26b29a49d8d7a3693af38b3e53ada00b',
        'reduced_latent.py':'1bbba885a015ea2d98775145b39987d2de593dbc43c7f20344108253e5011f75',
        'reduced_proxy.py':'f745a59cc562421ae763434d04c559d447a0f98bcd8b1d324f8fed0ca5d7435a',
        'block_data.py':'b1485b406d734c720d8d91a880047d4f5afcf8d325e2a2db7e1de71a86fd741b',
        'dynamic_codec.py':'2afaa30d3c2d0c4e7ff96890e2fd9fab49d35c53f94e4fbde7d67384370389c5'})
    for f,h in checked.items():
        assert digest(src.HERE/'src'/f)==h,f
    job=src.init_jobs()[False]
    for k in ('predictor','refiner'):
        assert digest(Path(job[k]))==plan[k]
    assert digest(a.student)==STUDENT
    for i in range(16,24):
        f=f'{i:02}.pt'
        assert digest(PILOT/'raw'/f)==prior['pilot_inputs'][f]
        assert digest(OLD/'observations'/f)==prior['measurements'][f]
    assert len(list((OLD/'private-parents').glob('*.pt')))==124
    model=src.Model('L')
    model.net.eval().requires_grad_(False)
    model.net.g_s.register_forward_pre_hook(forbid)
    _,opts,templates=src.load_manifest(a.config,Path.cwd(),'R4')['R4']
    assert opts.spatial and len(templates)==3
    templates[2].eval().requires_grad_(False)
    actor=ResponseActor()
    actor.load_state_dict(load(a.student))
    actor.to('cuda').eval().requires_grad_(False)
    meta=dict(protocol=PROTOCOL,code=digest(Path(__file__)),prior=PRIOR,student=STUDENT,
              predictor=plan['predictor'],refiner=plan['refiner'],config=plan['config_sha'],
              inputs=prior['pilot_inputs'],prior_rows=prior['measurements'],sources=checked,
              gpu=plan['gpu'],torch=plan['torch'],cuda=torch.version.cuda,steps=16,
              synthesis=0,entropy_coding=0,weights_updated=0,outputs={},parent_digests={})
    return NS(model=model,net=model.net,db=src.train_images(),templates=templates,
              proxy=src.load_proxy(job['predictor'],'cuda'),delta=src.load_delta(job['refiner'],'cuda'),
              actor=actor,meta=meta,plan=plan)

def energy(masks,err):
    return (masks*err[:,None].square()).sum((2,3))

def describe(c,f,cur,err,var):
    """Recompute every residual-dependent quantity, keeping signed actions fixed."""
    initial=energy(f.masks,err)
    if var is not None:
        initial[:,3]=(err.square()+var).sum()
    grad=src.convolutional_gradient(err,f.masks,c.templates[0])
    act=replay.actions(c.net,cur.state,cur.row,grad)
    support=src.pad_support([src.pack_support(err,f.masks)])
    comp=replay.components(support,act,cur.header,c.templates,(f.lum+err).clamp(0,255))
    z=replay.compute(support,comp,act,initial,f.area,cur.bits,cur.spent,16-cur.t)
    z['rate_gain']=(0. if cur.base else src.price(cur.spent))-src.price(cur.spent+comp[4][0])
    z['logits']=c.actor(z['x'][None],cur.valid)[0]
    z['noise']=comp[1][0].T
    z['full']=z['delta'][:,3]
    return z

def residual_sums(masks,est,truth):
    # Retain only region-wise sufficient statistics, never private frames or residual maps.
    diff=(est.double()-truth.double())[:,None]
    return torch.stack([(masks*diff.abs()).sum((0,2,3)),(masks*diff.square()).sum((0,2,3)),
                        (masks*diff).sum((0,2,3))])

def measure_functions(c,f,cur,x_b):
    return {
        'gain':lambda:c.proxy(cur.scene,c.templates[0]),
        'delta':lambda:c.delta(f.anchor,f.scene,f.lum,cur.state.q,cur.scene.corr,c.templates),
        'tca':lambda:c.net.tca(f.scene.h,cur.state.q),
        'actor':lambda:c.actor(x_b[None],cur.valid)
    }

def benchmark(c,f,cur,x_b,warm):
    # Single-image events on one stream. Exclude true residual reads, disk I/O and scoring.
    calls=measure_functions(c,f,cur,x_b)
    if warm:
        for _ in range(12):
            for fn in calls.values():
                fn()
        torch.cuda.synchronize()
    names=['gain','tca','actor'] if cur.base else ['gain','delta','tca','actor']
    events=[]
    for rep in range(5):
        order=names if (cur.t+rep)%2==0 else list(reversed(names))
        for name in order:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            events.append((name,start,end))
    torch.cuda.synchronize()
    for name,start,end in events:
        start.record()
        calls[name]()
        end.record()
    torch.cuda.synchronize()
    times={name:[] for name in names}
    for name,start,end in events:
        times[name].append(start.elapsed_time(end))
    assert all(len(seq)==5 and min(seq)>0 for seq in times.values())
    return times


def image(c,i,warm):
    file=f'{i:02}.pt'
    raw,old=load(PILOT/'raw'/file),load(OLD/'observations'/file)
    name=raw['name']
    assert name==old['name'] and ['hold',name]==c.plan['names'][i] and raw['fold']=='hold'
    assert len(raw['rows'])==len(old['rows'])==STEPS
    frame=replay.frame(c.model,*c.db.read([name]))
    s=frame.state
    q=s.q.clone().contiguous()
    e0=c.proxy(frame,c.templates[0])
    f=NS(scene=frame,masks=src.regions(s),lum=src.luma(s.image),anchor=(s.q,frame.corr,e0))
    f.area=f.masks.sum((2,3))
    assert f.area.shape==(1,4) and f.area.min()>0
    assert torch.equal(q,s.y.round())
    origin=src.bit_count(c.net,s)
    rows,refs=[],{}
    for t,(row,prev) in enumerate(zip(raw['rows'],old['rows'])):
        assert prev['step']==t+1==row['step']+1
        assert torch.equal(row['keys'],prev['keys']) and row['valid'].all()
        parent=src.sha(q.contiguous().cpu().numpy().tobytes())
        assert parent==prev['parent'] and ((parent not in refs)==prev['fresh'])
        mu,sd,corr=c.net.tca(frame.h,q)
        state=s._replace(q=q,mu=mu,sigma=sd)
        current=frame._replace(state=state,corr=corr)
        bits=src.bit_count(c.net,state)
        idx,d=row['keys'].to('cuda').unbind(-1)
        header=src.block_header(q,idx.contiguous(),d.to(q).contiguous())[None]
        base=torch.equal(q,s.q)
        cur=NS(t=t,row=row,state=state,scene=current,base=base,bits=bits,spent=bits-origin,
               header=header,valid=row['valid'].to('cuda')[None])
        # Generate both predictive inputs and actor scores before accessing the reference.
        ea,var=(e0,None) if base else c.delta(f.anchor,frame,f.lum,q,corr,c.templates)
        eb=c.proxy(current,c.templates[0])
        a=describe(c,f,cur,ea,var)
        b=describe(c,f,cur,eb,None)
        if base:
            assert torch.equal(ea,eb)
            for k in ('x','gain','rate_gain','logits'):
                assert torch.equal(a[k],b[k]),k
        x_gap=float((a['x'].cpu()-row['x']).abs().max())
        assert x_gap<.0011 and float((a['gain'].cpu()-prev['gain'][0]).abs().max())<.002
        rule=-(a['gain']+a['rate_gain'])
        rule_gap=float((rule.cpu()-row['rule']).abs().max())
        assert rule_gap<.002
        # C uses the complete cached residual, with the same feature pipeline as B.
        if parent not in refs:
            cache=OLD/'private-parents'/(Path(name).stem+'-'+parent+'.pt')
            refs[parent]=load(cache).to('cuda')
            c.meta['parent_digests'][cache.name]=digest(cache)
        truth=refs[parent]
        assert truth.shape==ea.shape==eb.shape
        ref=describe(c,f,cur,truth,None)
        torch.testing.assert_close(cpu(ref['initial']),prev['initial'][1],rtol=1.e-6,atol=.001)
        roi=.8*ref['initial'][0]+.18*ref['initial'][1]+.02*ref['initial'][2]
        if t==0:
            assert abs(float(roi)-raw['base_roi'])<.01
            base_roi,base_full=roi,ref['initial'][3]
        parent_obj=float((roi-base_roi)+.002*(ref['initial'][3]-base_full))
        assert abs(parent_obj-prev['parent_obj'])<.15
        changed=q.ne(s.q)
        out_of_range=(q-s.y).abs()>.5
        assert not (out_of_range & ~changed).any()
        fixed=[1,2,3,4,5,6,7,8,23,24,27]
        for v in (b,ref):
            assert torch.equal(a['x'][:,fixed],v['x'][:,fixed])
        stat=dict(t=t+1,parent=parent,base=base,fresh=prev['fresh'],keys=row['keys'],
                  x_gap=x_gap,rule_gap=rule_gap,parent_obj=parent_obj,
                  edited=int(changed.sum()),outside=int(out_of_range.sum()),
                  max_offset=float((q-s.y).abs().amax()),
                  errors=cpu(torch.stack([residual_sums(f.masks,e,truth) for e in (ea,eb,truth)])),
                  times=benchmark(c,f,cur,b['x'],warm and t==0))
        for k in ('x','gain','rate_gain','logits','linear','diagonal','initial','noise','full','projection_error'):
            stat[k]=cpu(torch.stack([arm[k] for arm in (a,b,ref)]))
            assert stat[k].isfinite().all(),k
        rows.append(stat)
        if row['choice']>=0:
            pos,sign=row['zkeys'][row['choice']].tolist()
            q.flatten()[pos]+=sign
    assert len(refs)==old['distinct']
    print(name,'unique',len(refs),'states',len(rows),'A max gaps',
          max(v['x_gap'] for v in rows),max(v['rule_gap'] for v in rows),flush=True)
    return dict(name=name,area=cpu(f.area[0]),rows=rows)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['config','dest','student']:
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    folder=a.dest/'records'
    assert not (folder/'manifest.json').exists()
    c=setup(a)
    folder.mkdir(exist_ok=True)
    for i in range(16,24):
        f=folder/f'{i}.pt'
        result=image(c,i,i==16)
        save(result,f)
        c.meta['outputs'][f.name]=digest(f)
    assert len(c.meta['parent_digests'])==124 and len(c.meta['outputs'])==8
    c.meta.update(states=128,candidates=18432,unique_parents=124,timing_repeats=5,
                  timing_warmup=12,arms=['initial_plus_delta','current_full_gain','true_residual'])
    (folder/'manifest.json').write_text(json.dumps(c.meta,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('PASS: 128 states, 18432 fixed signed candidates, 0 synthesis, no fitting or coding.')

if __name__=='__main__':
    main()
