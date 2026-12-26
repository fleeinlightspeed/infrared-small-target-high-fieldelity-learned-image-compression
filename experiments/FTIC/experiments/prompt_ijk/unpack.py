from pathlib import Path
import json,zlib,hashlib
import numpy as np
raw=Path('pred.z')
assert hashlib.sha256(raw.read_bytes()).hexdigest()=='ebf692c6a82b6e46087ec6cc61c8ca502e9a92a755cfd3845e44a739eb965461'
h,b=json.loads(zlib.decompress(raw.read_bytes()))
bits=np.unpackbits(np.frombuffer(zlib.decompress(Path('cores.bits').read_bytes()),'uint8'))
off=0
cores={}
for name,boxes in b.items():
    a=np.zeros((256,256),bool)
    for x,y,X,Y in boxes:
        n=(X-x)*(Y-y)
        a[y:Y,x:X]=bits[off:off+n].reshape(Y-y,X-x)
        off+=n
    cores[name]=np.flatnonzero(a).tolist()
assert 0<=len(bits)-off<8
s=zlib.compress(json.dumps([h,cores]).encode(),9)
assert hashlib.sha256(s).hexdigest()=='58674ab3134ce196620379b6371ee007a2e80bcd2c037bd839883bc2a8ee1270'
Path('cores.restore').write_bytes(s)
Path('cores.restore').replace('cores.z')
