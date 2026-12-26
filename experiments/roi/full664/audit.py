"""Standalone packet-only decoder. Needs the shared model, no image or GT."""
from pathlib import Path
import sys,hashlib,json,torch
sys.path.insert(0,str(Path.cwd()))
from codec import load,decode
D=Path('full664')
@torch.no_grad()
def audit():
    m=load('song')
    folders=sorted((D/'streams').iterdir())
    assert len(folders)==664
    samples=folders if '--all' in sys.argv else [folders[i] for i in (0,160,319,486,663)]
    n=0
    for folder in samples:
        for p in sorted(folder.glob('*.bin')):
            info=json.load(open(p.with_suffix('.json')))
            im,_=decode(m,'song',p.read_bytes())
            gray=(im[0].permute(1,2,0)@im.new_tensor([.299,.587,.114])*255).round().byte().cpu().numpy()
            assert hashlib.sha256(gray.tobytes()).hexdigest()==info['recon']
            n+=1
    assert n==5*len(samples)
    print('independent replay verified',n,'packets')
if __name__=='__main__':audit()
