"""Share identical first rounds of single-coordinate Z16 and Z32 without changing decisions.

An optional worker for a disjoint, not-yet-encoded slice. Each producer will skip
the corresponding record only if an atomically committed metadata file exists.
The pilot and publication require a deterministic GPU. There is no label reader.
"""
from shared_pair import *
from direct_a import memory_bound
import argparse

base_dir=HERE/'runs'
checks=HERE/'checks/single_prefix'
PROBES=[('train',v)for v in (0,1,5,7)]+[('test',v)for v in (0,1)]
def names(split):
    return (HERE/'inputs'/(split+'.txt')).read_text().splitlines()
def where(tag,k):
    return base_dir/tag/'packets'/(k[:-4]+'_z+0.json')
def compare_file(note,ref,raw,out):
    assert ref.is_file(),ref
    prior=json.loads(ref.read_text())
    assert prior['name']==note['name'] and prior['config']==note['config']
    assert prior['trace']==note['trace']
    for a,b in [(prior['base'],note['base']),(prior['trial'][0],note['trial'][0])]:
        assert {k:v for k,v in a.items() if k!='time'}=={k:v for k,v in b.items() if k!='time'}
    assert (ref.parent/(note['name'][:-4]+'_base.bin')).read_bytes()==raw
    assert (ref.parent/prior['trial'][0]['stream']).read_bytes()==out

@torch.no_grad()
def compute(m,db,cd,name,split,probe):
    x,c,b=db.read([name]);stem=name[:-4]
    begin=now()
    solver=Shared(m.net,x,b,c.bool(),cd.tmp)
    outputs=list(solver.generate(begin,target=16,saving=8,paired=0))
    assert [i for i,*_ in outputs]==[16,32]
    y,z=m.enc(x,b);r=z.round()
    raw,base=check_base(m,cd,x,c,b)
    assert solver.frame==raw
    items=[]
    for steps,seconds,(frame,q,tr) in outputs:
        short=steps==16
        tag=('TrainZ' if short else 'TrLongZ')if split=='train'else ('Zlocal'if short else 'TLongZ')
        packet_file=where(tag,name);p=packet_file.parent.parent
        output,im=cd.checked(q,r)
        assert output==frame and len(output)<=len(raw)
        assert tr['measured']==1+25*len(tr['trajectory']) and tr['joints']==0 and tr['tries']<=12
        pred=score_prediction(x,c,b,im)
        traj=tr['trajectory']
        if short:
            cfg=dict(arch='L',method='Z',tag=tag,split=split,steps=16)
            stream=stem+'_Z.bin'
            tr={k:v for k,v in tr.items()if k not in ['trajectory','index','joints']}
            objective=tr['objective_change']
        else:
            cfg=dict(arch='L',tag=tag,split=split,method='LongZ',grid='0',steps=32,fixed=True,target=16,saving=8,paired=0)
            stream=stem+'_z+0_s32.bin'
            assert pred['all_sse']<=base['all_sse']*1.01
            if pred['score']>base['score']:
                tr['post_decode_fallback']=True
                output=raw;q=y.round()
                pred={k:base[k] for k in pred}
            objective=pred['score']-base['score']
        trial=dict(step=steps,time=seconds,sha=sha(output),size=len(output),stream=stream,dy=1.,dz=1.,zidx=0,objective=objective,**pred)
        note=dict(name=name,config=cfg,base=base,trial=[trial],trace=tr)
        items.append((packet_file,note,output,q,traj))
    assert items[0][4]==items[1][4][:16]
    assert all(t['joint']==0 and t['searched']==24 for t in items[1][4])
    if len(items[0][4])<16:assert items[0][2]==items[1][2]
    sign=sha(json.dumps(items[0][4],sort_keys=True).encode())
    for file,note,output,q,traj in items:
        trial=note['trial'][0];steps=trial['step']
        tag=note['config']['tag']
        if probe:
            compare_file(note,file,raw,output)
            # Check both integer coordinates and hyperprior against independent runs.
            if steps==32 or split=='train':
                ref=tag if steps==32 else 'TrControlZ'
                source=base_dir/ref/(stem+'_z+0_s'+str(steps)+'.npz')
                with np.load(source,allow_pickle=False) as a:
                    assert np.array_equal(a['q'],q[0].cpu().numpy()) and np.array_equal(a['r'],r[0].cpu().numpy())
                if steps==16:
                    earlier=json.loads(where(ref,name).read_text())
                    assert earlier['trace']['trajectory']==traj
            else:
                with np.load(base_dir/'indices'/(stem+'.npz'),allow_pickle=False) as a:
                    assert np.array_equal(a['Z'],q[0].cpu().numpy()) and np.array_equal(a['z'],r[0].cpu().numpy())
            checks.mkdir(parents=True,exist_ok=True)
            out=checks/(stem+'_'+str(steps))
            save_text(out.with_suffix('.json'),note)
            out.with_suffix('.bin').write_bytes(output)
            store_numpy(out.with_suffix('.npz'),q=q[0].short().cpu().numpy(),r=r[0].short().cpu().numpy(),dy=np.float32(1.),idx=np.int8(0))
        else:
            assert split=='test' and not file.exists()
            path=file.parent.parent
            if steps==32:
                store_numpy(path/(stem+'_z+0_s32.npz'),q=q[0].short().cpu().numpy(),r=r[0].short().cpu().numpy(),dy=np.float32(1.),idx=np.int8(0))
                save_text(path/file.name,dict(config=note['config'],name=name,device=DEVICE,deterministic=True,
                           results=[trial],elapsed=trial['time'],shared_prefix=True))
            (file.parent/(stem+'_base.bin')).write_bytes(raw)
            (file.parent/trial['stream']).write_bytes(output)
            save_text(file,dict(**note,prefix_sha=sign))
    return dict(name=name,split=split,sha16=items[0][1]['trial'][0]['sha'],sha32=items[1][1]['trial'][0]['sha'],
                prefix=sign,rounds=len(items[0][4]),seconds=now()-begin,peak=torch.cuda.max_memory_allocated()//2**20,
                reserved=torch.cuda.max_memory_reserved()//2**20)

def fresh(series,j):
    # Do not even begin an optimization if a sequential writer has reached this neighbourhood.
    return not any(where(tag,k).exists() for k in series[max(0,j-6):j+1] for tag in ['L100_gao','TPair16'])

def run(args):
    memory_bound()
    assert os.getenv('CE_Z_POOL')=='1'
    m=Model('L');db=Images();cd=Coder(m)
    if args.probe:
        reports=[]
        for split,pos in PROBES:
            record=compute(m,db,cd,names(split)[pos],split,True)
            reports.append(record)
            print('identical prefix',record,flush=True)
        save_text(checks/'proof.json',reports)
        return
    proof=json.loads((checks/'proof.json').read_text())
    assert [(a['split'],a['name'])for a in proof]==[(k,names(k)[j])for k,j in PROBES]
    series=names('test')
    assert 32<=args.start<args.start+args.n<=len(series)
    for j in range(args.start,args.start+args.n):
        key=series[j]
        if any(where(t,key).exists() for t in ('Zlocal','TLongZ')) or not fresh(series,j):
            print('reserved for independent run',j,key,flush=True)
            continue
        note=compute(m,db,cd,key,'test',False)
        print('prefix complete',j+1,key,note['rounds'],round(note['seconds'],3),note['peak'],note['reserved'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--probe',action='store_true')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--n',type=int,default=0)
    run(p.parse_args())
