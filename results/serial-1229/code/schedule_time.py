"""One blocked, serial timing run on existing hold encodes of the very same actor."""
from pathlib import Path
import os,json,torch,sys
from base import DEVICE,sha
import eval_reduced_dynamic as ev
import dynamic_graph
from reduced_delta import load_delta
from reduced_proxy import load_proxy
N=Path(os.environ['N']);O=Path(os.environ['O']);C=Path(os.environ['C'])
def read(p):return json.loads(p.read_text())
@torch.no_grad()
def run():
    assert DEVICE=='cuda'
    arms=['E00','E03','I01','I02','I03','I04','I05','I06']
    cfg=C/'compact.json'
    policy=ev.load_manifest(cfg,Path.cwd())
    policies={k:dynamic_graph.enable(v) for k,v in policy.items()}
    pred={};jobs={};refs={}
    assert len({d['weights_sha256'] for d in read(cfg)})==1
    for arm in arms:
        root=N/'runs'/arm/'hold';conf=read(root/'config.json')
        assert conf['config']==read(cfg)
        [j]=conf['jobs']
        assert j['name']==arm and j['observation']=='zero' and j['stable_ties']
        assert ('refiner' in j)==(arm not in ('E03','I05','I06'))
        jobs[arm]=j
        refs[arm]={(r['name'],r['method']):r for r in read(root/'rows.json')}
        for key,digest,loader in [('predictor','sha256',load_proxy),('refiner','refiner_sha256',load_delta)]:
            if key not in j:continue
            p=Path(j[key]);assert sha(p.read_bytes())==j[digest]
            if str(p) not in pred:pred[str(p)]=loader(p,DEVICE)
    assert len(pred)==2
    db=ev.train_images();model=ev.Model('L');coder=ev.Coder(model)
    def encode(name,inp,arm):
        y,_=ev.encode(model,coder,policies,*inp,0,[jobs[arm]],pred,True)
        for key in ('L',arm):
            packet,_,stats=y[key];ref=refs[arm][name,key]
            assert sha(packet)==ref['sha'] and len(packet)==ref['size'] and stats['reconstructions']==0
        return dict(name=name,arm=arm,sha=ref['sha'],ms=1000*stats['seconds'],base=1000*y['L'][2]['seconds'],
                    edits=ref['edits'],blocks=stats['passes'],decisions=stats['decisions'],delta=stats.get('joint_calls',0))
    names=ev.partitions()['train'][583:]
    assert len(names)==64
    first=db.read(names[:1])
    for arm in arms:encode(names[0],first,arm)
    # Balanced first-order carryover design, 8 frames per order.
    rows=[]
    order=[0,1,7,2,6,3,5,4]
    for i,name in enumerate(names):
        inp=db.read([name])
        for pos,offset in enumerate(order):
            arm=arms[(offset+i)%len(arms)]
            rows.append(dict(pos=pos,**encode(name,inp,arm)))
        if i%8==7:print('complete',i+1,len(rows),'identical files')
    (O/'timings.json').write_text(json.dumps(dict(source=sha(Path(__file__).read_bytes()),
        gpu=torch.cuda.get_device_name(),jobs=jobs,rows=rows),indent=1))
    print('verified',len(rows),'timings')
if __name__=='__main__':run()
