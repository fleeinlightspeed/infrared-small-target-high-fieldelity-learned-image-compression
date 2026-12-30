"""Timing only. One frozen E00, same 64 frames. All outputs must match historical hashes."""
from collections import defaultdict
from pathlib import Path
import os,json,torch,functools
from base import DEVICE,sha,now
import eval_reduced_dynamic as ev
import reduced_dynamic as rd
import dynamic_graph
from reduced_delta import load_delta
from reduced_proxy import load_proxy
from dynamic_cache import FrameCache
N=Path(os.environ['N']);O=Path(os.environ['O']);C=Path(os.environ['C'])
def read(p):return json.loads(p.read_text())
class Measure:
    def __init__(self):
        self.on=False
        self.active=None
        self.base=True
        self.time=defaultdict(list)
    def observe(self,name,fn):
        @functools.wraps(fn)
        def call(*args,**kwargs):
            if not self.on:return fn(*args,**kwargs)
            assert self.active is None,(name,self.active)
            self.active=name
            t=now();r=fn(*args,**kwargs);t=(now()-t)*1000
            self.time[('L_' if self.base else 'edit_')+name].append(t)
            self.active=None
            return r
        return call
    def patch(self,x,k,name):
        setattr(x,k,self.observe(name,getattr(x,k)))

@torch.no_grad()
def run():
    assert DEVICE=='cuda'
    src=N/'runs/E00/hold'
    cfg=read(src/'config.json')
    [job]=cfg['jobs']
    assert job['name']=='E00' and job['observation']=='zero' and job['stable_ties']
    refs={(r['name'],r['method']):r for r in read(src/'rows.json')}
    assert len(refs)==128
    manifest=C/'compact.json'
    assert cfg['config']==read(manifest)
    policy=ev.load_manifest(manifest,Path.cwd(),method='R4')['R4']
    pro={'R4':dynamic_graph.enable(policy)}
    pred={};meter=Measure()
    for name,key,digest,loader in [('gain','predictor','sha256',load_proxy),('delta','refiner','refiner_sha256',load_delta)]:
        p=Path(job[key]);assert sha(p.read_bytes())==job[digest]
        pred[str(p)]=meter.observe(name,loader(p,DEVICE))
    db=ev.train_images();model=ev.Model('L');coder=ev.Coder(model)
    orig=ev.make_scene
    def init(*a,**kw):
        meter.base=True
        data=orig(*a,**kw)
        meter.base=False
        return data
    ev.make_scene=init
    meter.patch(model,'enc','analysis')
    meter.patch(FrameCache,'__init__','hyper')
    meter.patch(FrameCache,'encode','packet')
    meter.patch(model.net.tca,'forward','context')
    for key in ['proposal','one_block']:
        meter.patch(rd,key,key)
    rows=[]
    def encode(name,inp,on):
        meter.time.clear();meter.on=on
        y,_=ev.encode(model,coder,pro,*inp,0,[job],pred,True)
        meter.on=False
        for arm in ['L','E00']:
            packet,_,stats=y[arm];ref=refs[name,arm]
            assert sha(packet)==ref['sha'] and len(packet)==ref['size'] and stats['reconstructions']==0
        times=dict(meter.time)
        if on:
            assert len(times['L_packet'])==len(times['L_context'])==len(times['L_analysis'])==len(times['L_hyper'])==1
            assert len(times.get('edit_proposal',[]))==len(times.get('edit_one_block',[]))==ref['passes']
            assert len(times.get('edit_context',[]))==len(times.get('edit_delta',[]))==ref.get('joint_calls',0)
            assert len(times.get('edit_packet',[]))==int(ref.get('trial_bytes',0)>0)
        else:assert not times
        return dict(name=name,sync=on,total=stats['seconds']*1000,L=y['L'][2]['seconds']*1000,stages=times,sha=ref['sha'])
    names=cfg['names'];assert len(names)==64
    for on in [False,True]:encode(names[0],db.read(names[:1]),on)
    for i,n in enumerate(names):
        inp=db.read([n])
        for on in [i%2==0,i%2==1]:
            rows.append(encode(n,inp,on))
        if i%8==7:print('timed',i+1)
    (O/'stage.json').write_text(json.dumps(dict(source=sha(Path(__file__).read_bytes()),
        gpu=torch.cuda.get_device_name(),rows=rows),indent=1))
    print('verified',len(rows),'hash-identical E00 timing runs')
if __name__=='__main__':run()
