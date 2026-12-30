"""One serial, within-frame timing benchmark on 4 existing DEV encoders. No new policy."""
import json,os,sys,time,hashlib
from pathlib import Path
from dataclasses import replace
import torch
import evaluate as ex
import dynamic_graph as graph
import eval_reduced_dynamic as ev
from reduced_proxy import load_proxy
from reduced_delta import load_delta
from base import DEVICE,now,sha
N=Path(os.environ['N']);O=Path(os.environ['O']);C=Path(os.environ['C'])
arms=['E00','E02','E03','E04']
def read(path):return json.loads(path.read_text())
def save(name,x):(O/name).write_text(json.dumps(x,indent=1))
def sec(call):
    t=now()
    y=call()
    return 1000*(now()-t),y
class Recorder:
    def __init__(self,actor):
        self.actor=actor
        self.seen=None
    def block(self,obs,n,o):
        if self.seen is not None:self.seen.append((obs,n,o))
        return self.actor.block(obs,n,o)

@torch.no_grad()
def run():
    assert DEVICE=='cuda'
    graph.padded=ex.padded
    jobs={};refs={};params={};wrappers={};actors={}
    for arm in arms:
        root=N/'runs'/arm/'hold'
        conf=read(root/'config.json')
        [j]=conf['jobs']
        assert j['name']==arm and j['observation']=='zero' and j['policy']=='R4' and j['stable_ties']
        assert (arm in ('E00','E02'))==('refiner' in j)
        jobs[arm]=j
        rr=read(root/'rows.json')
        refs[arm]={(v['name'],v['method']):v for v in rr}
        assert len(rr)==len(refs[arm])==128
        for key,ck,loader in [('predictor','sha256',load_proxy),('refiner','refiner_sha256',load_delta)]:
            if key not in j:continue
            path=Path(j[key])
            assert sha(path.read_bytes())==j[ck]
            if str(path) not in params:params[str(path)]=loader(path,DEVICE)
        tag='rule' if arm in ('E02','E04') else 'learned'
        if tag not in actors:
            cfg=C/'compact.json' if arm=='E00' else N/'runs'/arm/'manifest.json'
            assert read(cfg)==conf['config']
            actor,opts,tmpl=ev.load_manifest(cfg,Path.cwd(),method='R4')['R4']
            if tag=='rule':
                assert actor is None and opts.mode=='rule'
                actor=ex.Step(None).eval()
                opts=replace(opts,mode='dynamic')
            assert (opts.rounds,opts.steps,opts.direct,opts.saving)==(4,32,128,16)
            actors[tag]=ex.CheckedGraph(actor)
            wrappers[tag]=(Recorder(actors[tag]),opts,tmpl)
        assert next(x for x in conf['config'] if x['name']=='R4')==next(x for x in read(C/'compact.json' if tag=='learned' else N/'runs/E02/manifest.json') if x['name']=='R4')
    assert len(params)==2
    names=ev.partitions()['train'][583:]
    assert len(names)==64
    db=ev.train_images();model=ev.Model('L');coder=ev.Coder(model)
    save('info.json',dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),python=sys.version,
         source=sha(Path(__file__).read_bytes()),names=names,order=arms,configs=jobs))
    def encode(arm,inp,k,name):
        tag='rule' if arm in ('E02','E04') else 'learned'
        y,_=ev.encode(model,coder,{'R4':wrappers[tag]},*inp,k,[jobs[arm]],params,True)
        for m in ('L',arm):
            packet,q,row=y[m]
            r=refs[arm][name,m]
            assert r['sha']==sha(packet) and r['size']==len(packet) and row['reconstructions']==0
        return dict(name=name,arm=arm,tag=tag,ms=1000*row['seconds'],L_ms=1000*y['L'][2]['seconds'],
                    sha=r['sha'],reason=r['reason'],blocks=r['passes'],steps=r['decisions'])
    inp=db.read(names[:1])
    for arm in arms:encode(arm,inp,0,names[0])
    rows=[]
    # Balanced order within each image. One actual complete serial encode at a time.
    order=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
    for k,name in enumerate(names):
        inp=db.read([name])
        for pos,id_ in enumerate(order[k%4]):
            rows.append(dict(pos=pos,**encode(arms[id_],inp,k,name)))
        if k%8==7:print('timing',len(rows),'file hashes OK')
    save('full.json',rows)
    # Record actual inputs separately, outside full timings. Both scorers use every block.
    micro=[]
    for k,name in enumerate(names):
        inp=db.read([name])
        arm=arms[k%4]
        tag='rule' if arm in ('E02','E04') else 'learned'
        rec=wrappers[tag][0];rec.seen=[]
        record=encode(arm,inp,k,name)
        states=rec.seen;rec.seen=None
        assert len(states)==record['blocks']
        for i,(obs,n,offset) in enumerate(states):
            assert n==8 and obs.rate.shape[-1]==144
            for rep in range(10):
                pair=['learned','rule']
                if (k+i+rep)%2:pair.reverse()
                for which in pair:
                    g=actors[which]
                    ms,trace=sec(lambda:g.block(obs,n,offset))
                    if rep>=2:micro.append(dict(name=name,arm=arm,i=i,rep=rep,which=which,ms=ms,
                                                decisions=len(trace),valid=int(obs.valid.sum())))
    save('micro.json',micro)
    print('OK',len(rows),'serial encodes',len(micro),'paired warmed block calls')
if __name__=='__main__':run()
