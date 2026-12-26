"""Verify saved pre-interruption checkpoints after isolated deterministic recomputation."""
import sys,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
def compare(archive,tag,number):
    samples=sorted((root/'checks'/archive).glob('*.npz'))
    assert len(samples)==int(number)>0
    details=[]
    for old in samples:
        with np.load(old,allow_pickle=False)as a,np.load(root/'runs'/tag/old.name,allow_pickle=False)as b:
            assert set(a.files)==set(b.files)=={'q','r','idx','dy'}
            assert all(np.array_equal(a[k],b[k])for k in a.files),old
            details.append(old.name+'  '+hashlib.sha256(old.read_bytes()).hexdigest()+'  equal q r dy idx')
    text='\n'.join(details)+'\n'
    file=root/'checks'/(archive+'_overlap.log')
    if file.exists():assert text==file.read_text()
    else:file.write_text(text)
    print('verified all',number,'pre-failure states in',archive)
if __name__=='__main__':compare(*sys.argv[1:])
