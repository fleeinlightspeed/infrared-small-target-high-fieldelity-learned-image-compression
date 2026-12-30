"""Recheck candidate identities, action scores, modeled inputs and decode evidence tensor by tensor."""
from report import ROOT,read,save_csv
from check_legacy import hashfile
from upstream_check import nested
import sys,torch
def load(p):return dict(nested(torch.load(p,map_location='cpu',weights_only=True)))
def run(mode):
    raw=mode=='raw'
    new=ROOT/'runs'/('ZC1' if raw else 'ZC2')/mode
    old=ROOT.parent/('z-pilot/result/raw' if raw else 'z-align/values')
    assert read(new/'plan.json')==read(old/'plan.json')
    table=[]
    for i in range(24 if raw else 16):
        name=f'{i:02d}.pt';a=load(old/name);b=load(new/name)
        assert set(a)==set(b)
        if raw:assert hashfile(new/name)==read(new.parent/'fit/digests.json')[name]
        arrays=values=0
        diffs=[]
        for k,x in a.items():
            y=b[k]
            if k.endswith('/seconds'):continue
            if torch.is_tensor(x):
                arrays+=1;values+=x.numel()
                if x.dtype!=y.dtype or not torch.equal(x,y):diffs.append(k)
            elif x!=y:diffs.append(k)
        table.append(dict(i=i,mode=mode,name=a['root/name'],tensors=arrays,elements=values,diffs=len(diffs),
            diff_examples=','.join(diffs[:3]),old=hashfile(old/name),new=hashfile(new/name),
            seconds=b['root/seconds'],extra=a['root/extra']))
    save_csv(ROOT/('z_recollected_'+mode+'.csv'),table)
    print(mode,'files',len(table), {k:sum(r[k] for r in table) for k in ['tensors','elements','diffs','extra','seconds']})
    assert not any(r['diffs'] for r in table)
if __name__=='__main__':run(sys.argv[1])
