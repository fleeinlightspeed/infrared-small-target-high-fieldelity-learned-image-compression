"""Count the dense layers' MACs for one fixed 144-row forward on CPU."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dynamic_policy import DynamicActor
from response_policy import ResponseActor


def dense(model,key):
    events=[]
    def capture(layer, inputs, output):
        assert inputs[0].shape[-1]==layer.in_features
        events.append(output.numel()*layer.in_features)
    for layer in model.modules():
        if isinstance(layer,torch.nn.Linear):
            layer.register_forward_hook(capture)
    x=torch.randn((1,144,28))
    valid=torch.ones((1,144),dtype=torch.bool)
    result=model(x,valid)
    params=sum(w.numel() for w in model.parameters())
    print(key,'weights',params,'MACs',sum(events))
    return params,sum(events),result


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    teacher=dense(ResponseActor(),'teacher')
    student=dense(DynamicActor(),'student')
    assert teacher[:2]==(8498,536880)
    assert student[:2]==(10983,823056)
    ops=student[2].slope.numel()+student[2].stop_slope.numel()
    assert ops==2309 and student[1]+24*ops==878472
    print('Dot products per step',ops,'MACs. Policy MACs through 24 steps',student[1]+24*ops)


if __name__=='__main__':
    check()
