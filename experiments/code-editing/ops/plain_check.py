"""CPU integrity check for three direct A controls."""
import json,hashlib,numpy as np
from pathlib import Path
from packets import parts
root=Path(__file__).resolve().parents[1]
def verify(n=4,split='train'):
    names=(root/'inputs'/(split+'.txt')).read_text().splitlines()[:n]
    assert len(names)==n
    counts={kind:0 for kind in ('Sharp','Feed','Unit')}
    for name in names:
        key=name[:-4]
        prior=None
        for k in counts:
            tag=('TryOne_'if split=='train'else 'Aone_')+k
            folder=root/'runs'/tag
            packet=folder/'packets'
            d=json.loads((packet/(key+'_z+0.json')).read_text())
            assert d['name']==name and d['config']==dict(arch='A',method=k,tag=tag,split=split,steps=1,fixed=True)
            assert len(d['trial'])==d['trace']['trials']==1
            ref=(packet/(key+'_base.bin')).read_bytes()
            if prior is None:prior=ref
            assert ref==prior and hashlib.sha256(ref).hexdigest()==d['base']['sha']
            cand=d['trial'][0]
            assert parts(packet/cand['stream'],cand)['magic']=='FLX1'
            with np.load(folder/(key+'_z+0_s1.npz'),allow_pickle=False)as a:
                assert a['q'].shape==(320,16,16)and a['r'].shape==(192,4,4)
                assert a['dy']==1. and a['idx']==0
            if k=='Unit':
                assert d['trace']['edits']in (0,1)and d['trace']['hyper']==0
            if not d['trace']['core']:assert cand['sha']==d['base']['sha']
            counts[k]+=int(cand['sha']!=d['base']['sha'])
    print('unmodified A decoder',split,len(names)*3,'verified. Nonidentical outputs',counts)
if __name__=='__main__':verify()
