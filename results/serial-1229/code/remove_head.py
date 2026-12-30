"""Produce a new ablation checkpoint, leaving all original weights intact."""
import torch,sys,json,hashlib,os
from pathlib import Path
p=Path(sys.argv[1])
key={'move':'slope','stop':'stop_slope'}[sys.argv[2]]
d=Path(os.environ['O'])
state=torch.load(p,map_location='cpu',weights_only=True)
removed={}
for k in (key+'.weight',key+'.bias'):
    removed[k]=dict(nonzero=int(state[k].count_nonzero()),count=state[k].numel(),norm=float(state[k].norm()))
    state[k].zero_()
torch.save(state,d/'ablated.pt')
(d/'head.json').write_text(json.dumps(dict(original=str(p),sha=hashlib.sha256(p.read_bytes()).hexdigest(),removed=removed),indent=2))

