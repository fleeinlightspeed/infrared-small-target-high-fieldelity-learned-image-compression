"""Apply the same prediction-only optimizer directly to the unmodified FTIC A."""
from paired import study
from base import *

def memory_bound():
    assert DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled()
    mb=int(os.getenv('CE_GPU_MIB','0'))
    if mb:
        torch.cuda.set_per_process_memory_fraction(mb*2**20/torch.cuda.get_device_properties(0).total_memory)
        print('allocator bound',mb,'MiB',flush=True)

def same_anchor(tag,n,start):
    root=HERE/'runs'
    pk=root/tag/'packets'
    base=root/'originalA'/'packets'
    for name in (HERE/'inputs/test.txt').read_text().splitlines()[start:start+n]:
        f=name[:-4]
        original=(base/(f+'.bin')).read_bytes()
        record=json.loads((pk/(f+'_z+0.json')).read_text())
        assert record['config']['arch']=='A' and record['name']==name
        assert (pk/(f+'_base.bin')).read_bytes()==original
        assert record['base']['sha']==sha(original)
    print(tag,'identical original A files',n,'peak',torch.cuda.max_memory_allocated()//2**20,'reserved',torch.cuda.max_memory_reserved()//2**20,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['gao','li02','naive'])
    p.add_argument('--n',type=int,default=32)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--steps',type=int,choices=(5,100),default=100)
    a=p.parse_args()
    assert 0<=a.start<a.start+a.n<=664
    memory_bound()
    label='A'+str(a.steps)
    checks='5'if a.steps==5 else '1,5,10,25,50,75,100'
    study('A',a.start,a.n,a.steps,label,[a.method],checks,40.,'pred')
    same_anchor(label+'_'+a.method,a.n,a.start)
