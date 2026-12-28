"""Fixed off-demonstration validation states. Never used for model selection.

Report the conditional action distribution before the learned STOP decision.
The G32 next-action labels are new observations from the old validation runs.
"""
import argparse
import csv
from pathlib import Path

import torch
from check_fraction import read
from markov import from_checkpoint
from states import batches, merge, read_visited, inputs
from labels import digest


def fixed_set(root):
    cache = root/'encoded'
    labels = read(cache/'labels.json')
    names = [n for n, m in labels.items() if m['group']=='val' and m['moves']]
    assert len(names)==16
    images = []
    for name in names:
        f = cache/'val'/Path(name).with_suffix('.pt')
        assert digest(f)==labels[name]['cache_sha']
        images.append(torch.load(f,weights_only=True,map_location='cpu'))
    encoded = {k:torch.stack([i[k] for i in images]) for k in images[0]}
    records, slots = merge([read_visited(root/'parent'/d,'val',cache,names,'cpu')
                             for d in ('r0','r1')])
    assert len(records['t'])==112 and not records['stop'].any()
    for i,t,moves in zip(records['image'],records['t'],records['history']):
        assert int(t)>0
        assert sorted(moves[:t].tolist())!=sorted(labels[names[i]]['moves'][:t])
    return encoded, records, slots


@torch.inference_mode()
def probe(model, encoded, records, slots):
    out = []
    for bundle in batches(slots,None,3,2):
        scene,q,cap,owner,row = inputs(model,encoded,records,bundle)
        pred = model.predict(scene,q,cap,owner)
        raw = pred.logits.flatten(1).float()
        idx,z = records['ids'][row], records['logits'][row]
        top = raw.topk(5,1).indices
        best = idx.gather(1,z.argmax(1,keepdim=True))
        logp = raw.log_softmax(1)
        mass = logp.gather(1,idx).masked_fill(~z.isfinite(),-torch.inf).exp().sum(1)
        nll = -logp.gather(1,best)[:,0]
        logits = logp.gather(1,idx).masked_fill(~z.isfinite(),0.)
        ce = -((z/2).softmax(1)*logits).sum(1)
        hit = (top[:,0]==best[:,0])
        support = ((idx==top[:,:1])&z.isfinite()).any(1)
        out.append(torch.stack([records['t'][row],nll,ce,hit,(top==best).any(1),
                                mass,support,pred.stop.ge(0)],1).double())
    data = torch.cat(out)
    assert data.isfinite().all()
    for region, keep in [('all',data[:,0]>0),('steps1-15',data[:,0]<16),
                         ('steps16-31',data[:,0]>=16)]:
        items = data[keep]
        vals = items.sum(0).tolist()
        n = len(items)
        yield dict(region=region, states=n, nll=vals[1]/n, soft_ce=vals[2]/n,
                   exact=int(vals[3]), top5=int(vals[4]), teacher_mass=vals[5]/n,
                   in_teacher_set=int(vals[6]), would_stop=int(vals[7]))


def run(root):
    torch.set_num_threads(2)
    dataset=fixed_set(root)
    weights={'P':root/'parent/P.pt'}
    for row in read(root/'rounds.json'):
        file=root/row['tag']/'stop/chosen.pt'
        assert digest(file)==row['checkpoint']
        weights[row['tag']]=file
    results=[]
    for name,file in weights.items():
        policy=from_checkpoint(file)
        for r in probe(policy,*dataset):
            results.append(dict(model=name,**r))
            if r['region']=='all':
                print(name, r, flush=True)
    with (root/'fixed_probe.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=results[0].keys())
        out.writeheader()
        out.writerows(results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
