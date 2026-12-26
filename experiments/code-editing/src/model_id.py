"""Compare L parameters independently of container, optimizer and checkpoint metadata."""
from pathlib import Path
import hashlib,torch
def id_of(state):
 d=hashlib.sha256()
 for k,x in sorted(state.items()):
  b=x.detach().cpu().contiguous()
  d.update(str((k,tuple(b.shape),str(b.dtype))).encode()+b'\n')
  d.update(b.numpy().tobytes())
 return d.hexdigest()
if __name__=='__main__':
 import sys
 s=torch.load(sys.argv[1],map_location='cpu',weights_only=True,mmap=True)
 print(len(s['model']),id_of(s['model']))
