"""Estimate matched uncertainty and compare the symbol readout to rounding heuristics."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import torch
import numpy as np
from labels import groups
from train_bc import VisualOnly
from symbol_probe import load,examples,compare


def run(a):
    torch.set_num_threads(2)
    data=json.loads(a.imitation.read_text())
    def counts(title,k):
        return np.array([q[k] for q in data[title]['per_image']])
    den=counts('distilled','moves')
    idx=np.random.default_rng(1729).integers(len(den),size=(10000,len(den)))
    out={}
    for k in ('ordered','overlap','cell','channel'):
        z=counts('distilled',k)-counts('frequency',k)
        out[k+'_diff']=dict(value=(z.sum()/den.sum()).item(),ci95=np.percentile(
            z[idx].sum(1)/den[idx].sum(1),[2.5,97.5]).tolist())
    model=VisualOnly().eval()
    model.load_state_dict(load(a.run/'chosen.pt'))
    te=examples(model,groups(a.split),'hold',a)
    valid=te['channel']>=0
    r=te['stats'][:,:,1]
    predicted_channel=r.abs().masked_fill(~valid,-torch.inf).argmax(-1)
    predicted_sign=(r[torch.arange(len(r)),predicted_channel]>0).long()
    win=(predicted_channel*2+predicted_sign)==te['label']
    multi=valid.sum(-1)>1
    reference=dict(by_image=torch.bincount(te['index'],win.float()).int().tolist(),
                   n=len(win),correct=int(win.sum()),correct_multi=int(win[multi].sum()),
                   channel=int((predicted_channel==te['label']//2).sum()),
                   n_multi=int(multi.sum()))
    out['largest_absolute_rounding_error']=reference
    probe=json.loads(a.symbol.read_text())
    results=[r['with_symbol'] for r in probe['seeds'].values()]
    means=[np.mean([r['by_image'][j] for r in results]).item() for j in range(len(den))]
    out['mean_network_minus_rounding_rule']=compare(dict(by_image=means),reference,te)
    out['seed_network_minus_rounding_rule']=[compare(r,reference,te) for r in results]
    a.out.write_text(json.dumps(out,indent=2))
    print({k:v for k,v in reference.items() if k!='by_image'},out['mean_network_minus_rounding_rule'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('data','bank','imitation','symbol','split','run','out'):
        p.add_argument('--'+x,type=Path,required=True)
    run(p.parse_args())
