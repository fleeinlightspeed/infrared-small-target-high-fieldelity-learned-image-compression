"""Distinguish a scalar correction from a new learned model."""
from report import ROOT,read
from check_legacy import hashfile
import torch,json
p=ROOT.parent/'reduced-followup/gain'
x,y=p/'proxy.pt',p/'scaled.pt'
a,b=[torch.load(f,map_location='cpu',weights_only=True) for f in (x,y)]
meta=read(p/'calibration.json')
assert set(b)==set(a)|{'factor'} and a['kind']==b['kind']=='gain'
assert set(a['state'])==set(b['state']) and all(torch.equal(v,b['state'][k]) for k,v in a['state'].items())
assert float(b['factor'])==meta['factor']
for arm,f in [('P01',x),('E00',y)]:
    assert hashfile(f)==read(ROOT/f'runs/{arm}/hold/config.json')['jobs'][0]['sha256']
z=dict(sha_unscaled=hashfile(x),sha_scaled=hashfile(y),identical_arrays=len(a['state']),**meta)
(ROOT/'gain_weights.json').write_text(json.dumps(z,indent=1))
print(z)
