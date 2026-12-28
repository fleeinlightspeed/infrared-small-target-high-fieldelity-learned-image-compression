"""Ensure that batched prefix logits match the actual inference function."""
from pathlib import Path
import tempfile

import torch

from train_rate import combine, evaluate, logits
from dynamic_codec import rate_risk
from dynamic_policy import DynamicActor, load_actor


def run():
    torch.manual_seed(4)
    torch.set_num_threads(2)
    model = DynamicActor()
    head = DynamicActor(rate_head=True).rate_head
    with tempfile.TemporaryDirectory() as d:
        src,dst = Path(d)/'actor.pt',Path(d)/'joined.pt'
        torch.save(model.state_dict(),src)
        combine(src,head.state_dict(),dst)
        infer = load_actor(dst,'cpu')
        x,ok = torch.randn(1,144,28),torch.rand(1,144)>.2
        actual,original = infer(x,ok),model(x,ok)
        for i in range(5):
            assert actual[i].equal(original[i])
        for n in (1,16,24,32):
            x[:,:,24] = 1/n
            index = torch.randperm(144)[:n]
            used = torch.nn.functional.one_hot(index,num_classes=144).cumsum(0).float()
            bits = torch.randn(n)*3
            keep,cols = used.topk(n,dim=1)
            batched = logits(head(x[0,cols]),keep,bits)
            pred = rate_risk(infer(x,ok).rate[0],used,bits)
            torch.testing.assert_close(batched.sigmoid(),pred)
            assert (pred>0).all() and (pred<1).all()
    e = evaluate(torch.tensor([-2.,0.,2.]),torch.tensor([0.,0.,1.]))
    assert e['auc']==1.
    print('Frozen action weights, risk logits and calibration metrics checked.')


if __name__=='__main__':
    run()
