"""Isolated tests of luminance postprocessing, no test-set choices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from residual_eval import *

@torch.no_grad()
def test():
    torch.manual_seed(2822)
    model=Filter().eval().to(DEVICE)
    assert sum(p.numel()for p in model.parameters())==36460
    raw=torch.linspace(0,255,256*256,device=DEVICE).reshape(1,1,256,256)
    e=torch.zeros_like(raw)
    e[0,0,34:37,74:77]=6.
    m=(e!=0).float()
    assert model(raw).equal(raw) and model(raw,e,m).equal(raw+e)
    model.blocks[-1].weight.fill_(.01)
    changed=model(raw,e,m)
    assert (changed[m>0]==(raw+e)[m>0]).all()
    non_marked=m==0
    assert (changed[non_marked]!=raw[non_marked]).any()
    large=torch.randn(1,1,512,512,device=DEVICE)
    assert model(large).shape==large.shape
    assert model(raw).equal(model(raw,e*0,m*0))
    gt=m[0,0].cpu().numpy()>0
    record=analyze_view(changed,{},'test',123,gt,raw[0,0].cpu().numpy(),bounds(gt))
    assert record['target_px']==9 and len(record['cuts'])==1
    assert len(base64.b64decode(record['cuts'][0]))==4096
    print('ok',DEVICE,'initial identity, support projection, 256 and 512, target rows')
if __name__=='__main__':
    from residual_net import Filter
    test()
