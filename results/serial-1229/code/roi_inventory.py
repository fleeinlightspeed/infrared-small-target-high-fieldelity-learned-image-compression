"""Private-source metadata only. No image, rollout input tensor or label is exported."""
import json,hashlib,os
from pathlib import Path
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def collect():
    d=Path('roi-markov-1227/g32-v1')
    x=Path('roi-joint-1227/g32-v1')
    sources={'bc':Path('roi-distill-1227/full01/run/student')}
    for name in ['main','conv']:
        for sub in (x/name).glob('T*'): sources[name+sub.name]=sub
    for name in ['state1','control1','aoffline','mild','align1','align2','guide1','guide2','stop','stopA']:
        sources[name]=d/name
    for i in range(1,7):
        for stage in ['action','stop']:
            sources['R0'+str(i)+stage]=Path('roi-dagger30-1228/run1/R0'+str(i))/stage
    result={}
    for name,f in sources.items():
        if not (f/'config.json').is_file(): continue
        c=read(f/'config.json')
        result[name]=dict(config=c,chosen=read(f/'chosen.json'),path=str(f),
                         weights={p.name:digest(p) for p in sorted(f.glob('*.pt')) if p.is_file()})
    print('summary',len(result),'directories')
    Path(os.environ['O'],'receipt.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':collect()

