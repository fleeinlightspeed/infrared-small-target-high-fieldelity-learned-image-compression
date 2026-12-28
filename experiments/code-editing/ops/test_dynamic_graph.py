"""Padded rollout, varying offsets and graph replay against eager control."""
import argparse

from test_response_policy import fake
from dynamic_graph import GraphActor, padded, unpack
from dynamic_policy import DynamicActor
from dynamic_rounds import one_block
from edit_world import observe

import torch


def run(cuda):
    torch.manual_seed(315)
    torch.set_num_threads(2)
    device = 'cuda' if cuda else 'cpu'
    actor = DynamicActor().eval().requires_grad_(False).to(device)
    fast = GraphActor(actor) if cuda else None
    with torch.no_grad():
        for n in ([8,24,32] if cuda else range(1,33)):
            for offset in [0.,5.,-6.]:
                data = fake(1,144)
                data['rate'] = torch.randn_like(data['rate'])*2
                data['initial'][:,3] = 150000.
                data['linear'][:,:3] -= 20.
                data['valid'][:,12:] = offset<=0
                obs = observe({k:v.to(device) for k,v in data.items()},torch.arange(144,device=device))
                bit = torch.tensor([[offset]],device=device)
                old,_ = one_block(obs,actor,'dynamic',n,bit)
                result = fast.block(obs,n,bit) if cuda else unpack(padded(actor,obs,n,bit))
                assert len(old)==len(result)
                assert all(all(x.equal(y) for x,y in zip(a,b)) for a,b in zip(old,result))
    if cuda:
        print('graphs',len(fast.graphs),'invocations',fast.executions,'setup',fast.setup_seconds)
    print(device,'eager and replayed actions, distortion and bits match')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda',action='store_true')
    run(parser.parse_args().cuda)
