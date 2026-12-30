"""Verify whether the nominally trainable anchor actually changed and check the untouched estimator."""
from report import ROOT,read,save_csv
from check_legacy import hashfile
import torch,json,sys
def load(p):return torch.load(p,map_location='cpu',weights_only=True)['state']
def anchor(ids):
    p=ROOT.parent/'reduced-followup/latent/proxy.pt'
    state=load(p)
    rows=[];n=sum(t.numel() for t in state.values())
    for k in ids:
        d=ROOT/'runs'/k/'fit'
        opt=read(d/'config.json')
        assert opt['args']['model']=='split'
        assert opt['initial']==hashfile(p)
        v=load(d/'final.pt')
        changed=[(v['anchor.'+key]-t).abs() for key,t in state.items()]
        size=sum(int(x.count_nonzero()) for x in changed)
        nts=sum(bool(x.count_nonzero()) for x in changed)
        assert opt['args']['unfreeze']==(size>0)
        assert opt['weights']==opt['trainable']+(0 if size else n)
        row=dict(arm=k,changed=size,total=n,tensors_changed=nts,tensors=len(state),max_delta=max(float(a.max()) for a in changed))
        rows.append(row);print(k,'changed',size,'of',n,'values, max',row['max_delta'])
    save_csv(ROOT/'anchors.csv',rows)
if __name__=='__main__':anchor(sys.argv[1:] or ['G02','G03','G04'])
