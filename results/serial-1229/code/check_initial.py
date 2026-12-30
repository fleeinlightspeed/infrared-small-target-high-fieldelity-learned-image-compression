"""Check tensor-level initialization conditions, ignoring PyTorch ZIP names."""
import torch,sys,json
from pathlib import Path
from report import ROOT,read,save_csv
def state(path):
    return torch.load(path,map_location='cpu',weights_only=True)
def verify(arms):
    table=[]
    root=ROOT/'runs'
    ref=state(root/'U01/fit/epoch_000.pt')
    for k in arms:
        d=root/k/'fit'
        meta=read(d/'config.json')
        mode=meta['args']['start']
        x=state(d/'epoch_000.pt')
        properties=dict(arm=k,start=mode,init_tensor_sha=meta['init_tensor_sha'],check=None,
                        common_ref_equal=None,zero_init=None,projected=None,untrained_static=None)
        if mode in ('copy','project'):
            ref0=state(ROOT.parent/meta['args']['teacher'])
            properties['common_ref_equal']=all(torch.equal(v,x[key]) for key,v in ref0.items())
            assert properties['common_ref_equal']
        if mode=='scratch' and meta['args']['seed']==1729:
            assert all(torch.equal(v,x[key]) for key,v in ref.items())
            properties['common_ref_equal']=True
        if mode=='load':
            ref0=state(ROOT.parent/meta['args']['init'])
            assert all(torch.equal(v,x[key]) for key,v in ref0.items() if not meta['args']['constant'] or 'slope' not in key)
            properties['common_ref_equal']=True
        if mode in ('copy','scratch') or meta['args']['constant']:
            properties['zero_init']=all(not bool(v.count_nonzero()) for key,v in x.items() if 'slope' in key)
            assert properties['zero_init']
        if mode=='project' and not meta['args']['constant'] and meta['args']['teacher'].endswith('T02/fit/grpo_best.pt'):
            v=state(root/'D01/fit/init_best.pt')
            properties['projected']=all(torch.equal(t,x[key]) for key,t in v.items())
            assert properties['projected']
        if meta['args']['constant']:
            properties['untrained_static']=all(not bool(v.count_nonzero()) for key,v in state(d/'final.pt').items() if 'slope' in key)
            assert properties['untrained_static']
        properties['check']='passed'
        table.append(properties)
    save_csv(ROOT/'initializations.csv',table)
    print('tensor checks OK',len(table))
if __name__=='__main__':
    verify(sys.argv[1:] or [f.parent.parent.name for f in sorted((ROOT/'runs').glob('*/fit/epoch_000.pt')) if (f.parent/'orders.json').exists()])

