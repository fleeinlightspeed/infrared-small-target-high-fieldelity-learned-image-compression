"""Check the accelerated 100-step trace against normal CUDA execution."""
from pathlib import Path
import numpy as np,json,sys
root=Path(__file__).resolve().parents[1]/'runs'
for k in sys.argv[1:]:
    ref=root/('L100_'+k);fast=root/('Fast100_'+k)
    old=json.loads((ref/'001114_z+0.json').read_text())
    new=json.loads((fast/'001114_z+0.json').read_text())
    assert new['cuda_graph'] and old['device']==new['device']=='cuda'
    assert old['seed']==new['seed']
    print(k,round(old['elapsed'],2),'s ->',round(new['elapsed'],2),'s total')
    for a,b in zip(old['results'],new['results']):
        s=a['step'];assert b['step']==s
        name=f'001114_z+0_s{s}'
        l=np.load(ref/(name+'.npz'));r=np.load(fast/(name+'.npz'))
        eq=(ref/'packets'/(name+'.bin')).read_bytes()==(fast/'packets'/(name+'.bin')).read_bytes()
        print(s,eq,int(np.sum(l['q']!=r['q'])),int(np.sum(l['r']!=r['r'])),float(l['dy']-r['dy']))
        assert eq and all(np.array_equal(l[v],r[v])for v in ('q','r','idx','dy'))
print('ALL BIT EXACT')
