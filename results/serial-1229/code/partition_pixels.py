"""CPU-only exact data integrity audit on the actual image sources the FTIC-L loaders use."""
from pathlib import Path
import numpy as np
from zipfile import ZipFile
from PIL import Image
import hashlib,io,os,json
from collections import defaultdict
def read(p):return json.loads(p.read_text())
def sha(v):return hashlib.sha256(v).hexdigest()
def run():
    n=Path(os.environ['N']);c=Path(os.environ['C']);o=Path(os.environ['O'])
    splitter=read(Path('large/split.json'))
    test=(c/'inputs/test.txt').read_text().splitlines()
    parts={'fit':splitter['train'][:583],'val':splitter['val'],'hold':splitter['train'][583:],'test':test}
    assert [len(i) for i in parts.values()]==[583,16,64,664]
    assert parts['test']==read(n/'runs/E01/test/config.json')['names']
    assert parts['hold']==read(n/'runs/E00/hold/config.json')['names']
    assert parts['fit']==read(n/'runs/T01/fit/config.json')['fit']
    assert len({i for v in parts.values() for i in v})==1327
    records=[]
    for title,names in parts.items():
        archive=c/'inputs'/('raw.zip' if title=='test' else 'correction/train.zip')
        with ZipFile(archive) as db:
            for name in names:
                with Image.open(io.BytesIO(db.read(name))) as inp:
                    x=np.array(inp.convert('RGB'))
                assert x.shape==(256,256,3)
                group=[sha(np.rot90(img,k).tobytes()) for img in [x,x[:,::-1]] for k in range(4)]
                records.append(dict(name=name,part=title,rgb=group[0],d4=min(group)))
        print('source',title,len(names))
    summary={}
    for key in ['rgb','d4']:
        dup=defaultdict(list)
        for z in records:dup[z[key]].append([z['part'],z['name']])
        repeated=[t for t in dup.values() if len(t)>1]
        cross=[t for t in repeated if len(set(k for k,n in t))>1]
        summary[key]=dict(unique=len(dup),groups=repeated,between=cross)
        print(key,len(dup),'unique',len(repeated),'repeated groups',len(cross),'cross-split groups')
    (o/'partition_summary.json').write_text(json.dumps(summary,indent=1))
    (o/'frame_fingerprints.json').write_text(json.dumps(records,indent=1))
if __name__=='__main__':run()
