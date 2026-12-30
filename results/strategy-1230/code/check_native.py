"""CPU shape/logic test using synthetic inputs and the saved M07 proxy/actor assets."""
import json
from pathlib import Path
import torch
from dynamic_codec import load_manifest,Scene
from search_student import State
from reduced_dynamic import correct_reduced
from reduced_proxy import load_proxy
from reduced_delta import load_delta
from strategy_native import decide
from assess import sources

class Tiny:
    def _likelihood(self,q,sigma,mu):
        return torch.exp(-(q-mu).abs()/sigma)*.75
    def tca(self,h,q):return q*.05,q.abs()+.25,q.sin()*.1
    def g_s(self,*args):raise AssertionError('no synthesis in encoding')
class DummyCache:
    def __init__(self):self.qs=[]
    def remember(self,q,m,s):self.qs.append(q.clone())
    def encode(self,q):return b'X'
@torch.no_grad()
def test():
    torch.set_num_threads(2)
    torch.manual_seed(91)
    folder=Path(__file__).resolve().parents[2]/'serial-1229/encoder'
    bases=folder/'plans/M07'
    actor,opts,tpl=load_manifest(bases/'manifest.json',folder)['R4']
    job=json.loads((bases/'suite.json').read_text())[0]
    gain=load_proxy(folder/job['predictor'],'cpu')
    delta=load_delta(folder/job['refiner'],'cpu')
    net=Tiny()
    cases=[]
    for side in [16,32]:
        size=side*16
        x=torch.rand(1,3,size,size)
        c=torch.zeros(1,1,size,size)
        c[:,:,86:91,92:96]=1
        box=torch.nn.functional.max_pool2d(c,13,1,6)
        y=torch.randn(1,320,side,side)*.13
        y[:,:4]*=10
        q=y.round()
        mu,sd,corr=net.tca(None,q)
        s=State(y,q,mu,sd,x,c,box)
        scene=Scene(b'abc',s,None,None,corr,1.,0.,DummyCache())
        frame,changed,info=decide(net,None,scene,actor,opts,tpl,gain,delta)
        assert info['reconstructions']==0 and info['passes']>=1
        if side==16:
            duplicate=scene._replace(cache=DummyCache())
            _,ref,truth=correct_reduced(net,None,duplicate,actor,opts,tpl,mode='zero',
                    predictor=gain,refiner=delta,roi_only=True,stable_ties=True)
            assert ref.equal(changed)
            for k in ('attempted','passes','reason','decisions','planned'): assert truth[k]==info[k]
            assert len(scene.cache.qs)==len(duplicate.cache.qs)
            assert all(x.equal(y) for x,y in zip(scene.cache.qs,duplicate.cache.qs))
        cases.append(dict(side=size,passes=info['passes'],edits=int((changed-q).abs().sum()),
                          choices=info['decisions'],committed_paths=len(scene.cache.qs)))
    print(json.dumps(dict(cases=cases,synthesis=False,matched256=True,simulated=True),indent=1))
if __name__=='__main__':test()
