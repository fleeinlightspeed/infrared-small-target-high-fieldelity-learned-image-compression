"""Independent, CPU-only check of single-point 16/32 shared iterations."""
import json,hashlib,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cache=root/'checks/single_prefix'
runs=root/'runs'
def read(p):return json.loads(p.read_text())
def digest(x):return hashlib.sha256(x).hexdigest()
def packet(k,stem):return runs/k/'packets'/(stem+'_z+0.json')
def trace_sha(t):return digest(json.dumps(t[:16],sort_keys=True).encode())
def check():
    trials=read(cache/'proof.json')
    assert len(trials)==6
    keys=set()
    for row in trials:
        name=row['name'];stem=name[:-4]
        train=row['split']=='train'
        assert name not in keys
        keys.add(name)
        for n in (16,32):
            method=(('TrainZ' if train else 'Zlocal') if n==16 else ('TrLongZ' if train else 'TLongZ'))
            ref=packet(method,stem)
            saved=read(ref)
            path=cache/(stem+'_'+str(n))
            computed=read(path.with_suffix('.json'))
            assert saved.keys()<=computed.keys()
            for k in ('name','config','trace'):assert saved[k]==computed[k]
            if n==32:assert trace_sha(saved['trace']['trajectory'])==row['prefix']
            elif train:assert digest(json.dumps(read(packet('TrControlZ',stem))['trace']['trajectory'],sort_keys=True).encode())==row['prefix']
            trial=saved['trial'][0]
            for a,b in [(trial,computed['trial'][0]),(saved['base'],computed['base'])]:
                assert {k:v for k,v in a.items() if k!='time'}=={k:v for k,v in b.items() if k!='time'}
            raw=path.with_suffix('.bin').read_bytes()
            assert raw==(ref.parent/trial['stream']).read_bytes()
            assert digest(raw)==trial['sha']==row['sha'+str(n)]
            if n==16 and not train:
                src=runs/'indices'/(stem+'.npz');q='Z';r='z'
            else:
                src=runs/(method if n==32 else 'TrControlZ')/(stem+'_z+0_s'+str(n)+'.npz')
                q='q';r='r'
            with np.load(path.with_suffix('.npz'),allow_pickle=False)as a,np.load(src,allow_pickle=False)as b:
                assert np.array_equal(a['q'],b[q]) and np.array_equal(a['r'],b[r])
                assert int(a['idx'])==0 and float(a['dy'])==1.
    print('shared single-point pilot',2*len(keys),'independent bitstreams and latents identical')
    if (root/'tables/joint664/stats.json').exists():
        total=0;rounds=0
        for n in (root/'inputs/test.txt').read_text().splitlines():
            a,b=[read(packet(tag,n[:-4]))for tag in ['Zlocal','TLongZ']]
            if 'prefix_sha'not in a and 'prefix_sha'not in b:continue
            t=b['trace']['trajectory'][:16]
            assert a['prefix_sha']==b['prefix_sha']==trace_sha(t)
            assert a['base']['sha']==b['base']['sha']
            assert a['trace']['measured']==1+25*len(t)
            rounds+=len(t);total+=1
        print('shared single-point production',total,'images',rounds,'shared iterations')
if __name__=='__main__':check()
