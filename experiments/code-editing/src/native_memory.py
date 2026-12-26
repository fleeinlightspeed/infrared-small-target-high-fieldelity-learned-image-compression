"""Check memory placement against saved independent 512x512 training runs."""
from native import *
import argparse
@torch.no_grad()
def prove(n):
    assert DEVICE=='cuda'and os.getenv('CE_HOST_POOL')=='1'
    assert torch.are_deterministic_algorithms_enabled() and n in (1,2)
    # Retain the same set of model parameters as in native.stage('both', ...).
    a=read_a();fe=Features().to(DEVICE)
    m=Model('L');cd=NativeCoder(m);db=NativeData()
    report=[]
    for name in names('train')[:n]:
        p=folder('train','search');gold=json.loads((p/(name[:-4]+'.json')).read_text())
        assert gold['name']==name and gold['split']=='train'
        x,c,b=db.read([name])
        base,stats=check_base(m,cd,x,c,b)
        keys=gold['choices']
        a_stream,_,_=wire.encode(a,x,DIMS,MODE,cd.tmp)
        assert a_stream==(p/keys['A']['stream']).read_bytes()
        assert base==(p/keys['L']['stream']).read_bytes()
        with np.load(p/(name[:-4]+'.npz'),allow_pickle=False)as arr:
            for method,weights in [('Z',(16,8,0)),('Pair',(12,6,6))]:
                solver=Large(m.net,x,b,c.bool(),cd.tmp)
                assert solver.frame==base
                for steps,elapsed,(trial,candidate,tr)in solver.generate(now(),target=weights[0],saving=weights[1],paired=weights[2]):
                    ref=keys[method+str(steps)]
                    stored=(p/ref['stream']).read_bytes()
                    original=ref['trace'].copy()
                    if original.pop('post_decode_fallback',False):
                        _,img=cd.checked(candidate,torch.from_numpy(arr['hyper']).float().unsqueeze(0).to(DEVICE))
                        assert score_prediction(x,c,b,img)['score']>stats['score']
                        trial=base;candidate=solver.q
                    assert trial==stored and sha(trial)==ref['sha'] and tr==original
                    assert np.array_equal(candidate[0].cpu().numpy(),arr[method+str(steps)])
                    item=dict(name=name,method=method+str(steps),sha=sha(trial),rounds=len(tr['trajectory']),
                      elapsed=elapsed,allocated=torch.cuda.max_memory_allocated()//2**20,reserved=torch.cuda.max_memory_reserved()//2**20)
                    report.append(item)
                    print('identical host storage',item,flush=True)
    assert len(report)==n*4
    save_text(HERE/'checks/native_storage.json',report)
def execute():
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--mode',choices=['probe','both','search'],default='probe')
    p.add_argument('--start',type=int,default=0)
    a=p.parse_args()
    assert os.getenv('CE_HOST_POOL')=='1'and os.getenv('CE_GRAPH')=='0'
    mb=int(os.getenv('CE_GPU_MIB','0'))
    if mb:
        prop=torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(mb*1024**2/prop.total_memory)
        print('allocator bound',mb,'MiB',flush=True)
    if a.mode=='probe':prove(a.n)
    else:stage(a.mode,'test',a.start,a.n)
if __name__=='__main__':execute()
