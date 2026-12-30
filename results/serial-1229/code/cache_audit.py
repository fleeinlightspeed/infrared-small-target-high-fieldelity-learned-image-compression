"""Check response-library provenance without copying private response arrays."""
from pathlib import Path
import hashlib,json,sys
def read(f):return json.loads(f.read_text())
def audit(old,new,dst):
    x,y=[read(t/'config.json') for t in [old,new]]
    a,b=[read(t/'hashes.json') for t in [old,new]]
    assert all(x[k]==y[k] for k in ('options','chunk','frozen','fit','source','device','torch','split_sha256'))
    assert y['names']==x['fit'] and len(y['fit'])==583 and not y['hold']
    assert set(b)=={f'{p}/{Path(i).stem}.pt' for p in ('train','context') for i in y['fit']}
    mismatch=[k for k,v in b.items() if a[k]!=v]
    equal_tensors=[]; largest_abs=[]
    if mismatch:
        import torch
        for k in mismatch:
            s,t=[torch.load(d/k,map_location='cpu',weights_only=True) for d in [old,new]]
            assert set(s)==set(t)
            if all(s[m].equal(t[m]) for m in s): equal_tensors.append(k)
            else: largest_abs.append((k,max(float((s[m].double()-t[m].double()).abs().max()) for m in s)))
    result=dict(fit=len(y['fit']),same_bytes=len(b)-len(mismatch),files=len(b),same_content=len(b)-len(largest_abs),
        archive_difference=equal_tensors,tensor_difference=largest_abs,train_hash=hashlib.sha256((new/'hashes.json').read_bytes()).hexdigest())
    print('same files',result['same_bytes'],'identical tensors',result['same_content'],'of',len(b))
    dst.write_text(json.dumps(result,indent=1))
if __name__=='__main__':audit(*(Path(k) for k in sys.argv[1:]))

