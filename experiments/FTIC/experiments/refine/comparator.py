"""A and L ablations. Require exact reproduction of every starting packet."""
import sys,torch,importlib.util,json
from search import BASE,HERE,model,sha,Search
from balance import Balance
import score
spec=importlib.util.spec_from_file_location('packet_runner',HERE/'run.py')
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
def load(source):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    folder={'A':'sft_acdef','L':'drop_lm'}[source]
    p=HERE.parent/folder/source/'epoch_100.pt'
    assert sha(p)==p.with_suffix('.sha256').read_text().split()[0]
    ck=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
    assert ck['epoch']==100 and ck['config']['group']==source
    net=model('A' if source=='A' else 'Q')
    net.load_state_dict(ck['model'],strict=True)
    net.eval().requires_grad_(False)
    net.entropy_bottleneck.update(force=True)
    return net
if __name__=='__main__':
    tag=sys.argv[1]
    source,engine,steps={'Y':('A',Search,8),'Z':('L',Balance,16),'AX':('A',Balance,16)}[tag]
    runner.load_model=score.load_model=load
    orig=runner.images('test')
    folder=HERE.parent/('sft_acdef' if source=='A' else 'drop_lm')/source/'eval_100'
    class Checked(engine):
        count=0
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            p=orig[Checked.count]
            assert (folder/(p.stem+'.flx')).read_bytes()==self.frame,p
            Checked.count+=1
    runner.Search=Checked
    if '--decode' in sys.argv:
        score.score(tag)
    else:
        runner.run(source,tag,'test',0,steps,16,.30,.002,0,0)
        assert Checked.count==664
