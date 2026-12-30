"""Check a frozen historical secondary network, its training set and all logged steps."""
from pathlib import Path
import torch,json,sys,hashlib
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def nested(obj,k='root'):
    if isinstance(obj,dict):
        for name,x in obj.items():
            yield from nested(x,k+'/'+str(name))
    elif isinstance(obj,(list,tuple)):
        for i,x in enumerate(obj):
            yield from nested(x,k+'/'+str(i))
    else:yield k,obj
def contents(p):
    return dict(nested(torch.load(p,weights_only=True,map_location='cpu')))
def compare(a,b):
    x=contents(a);y=contents(b)
    assert set(x)==set(y)
    mismatches={}
    arrays=0
    for k,t in x.items():
        if torch.is_tensor(t):
            arrays+=1
            assert torch.is_tensor(y[k]) and t.dtype==y[k].dtype and t.shape==y[k].shape
            if not torch.equal(t,y[k]):
                mismatches[k]=float((t.double()-y[k].double()).abs().max())
        elif t!=y[k]:
            mismatches[k]=[t,y[k]]
    h1,h2=digest(a),digest(b)
    return dict(file=a.name,actual=h1,old=h2,exact_file=h1==h2,arrays=arrays,exact_contents=not mismatches,mismatches=mismatches)
def read(p):return json.loads(p.read_text())
def logged(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def run(kind,out,ref):
    spatial=kind in ['world','spatial']
    cfg='config.json' if spatial else 'fit.json'
    logs='metrics.jsonl' if spatial else 'learning.jsonl'
    files=['world.pt'] if spatial else (['delta.pt'] if kind=='delta' else ['proxy.pt'])
    if kind=='gain':files.append('scaled.pt')
    c,f=read(out/cfg),read(ref/cfg)
    if spatial:
        for obj in (c,f):
            obj['args'].pop('out')
            if kind=='spatial':
                start=obj['args'].pop('start')
                obj['hashes']['start']=obj['hashes'].pop(start)
    diff=[k for k in set(c)|set(f) if c.get(k)!=f.get(k)]
    a,b=logged(out/logs),logged(ref/logs)
    z='epoch' if spatial else 'step'
    assert len(a)==len(b) and [t[z] for t in a]==[t[z] for t in b]
    def metric(e):
        return {k:v for k,v in e.items() if k not in ('time','seconds','peak_mib','elapsed','peak','memory_mib')}
    weights=[compare(out/file,ref/file) for file in files]
    chosen={} if spatial else dict(new=read(out/'best.json')['step'],original=read(ref/'best.json')['step'])
    doc=dict(kind=kind,original=str(ref),metadata_differences=diff,records=len(b),
             same_records=sum(metric(x)==metric(y) for x,y in zip(a,b)),last=a[-1][z],chosen=chosen,
             weights=weights,old_seconds=b[-1].get('seconds'),training_seconds=a[-1].get('seconds'))
    (out.parent/'comparison.json').write_text(json.dumps(doc,indent=1,allow_nan=False))
    print(kind,'metadata differences',diff,'log matches',doc['same_records'],len(b),'chosen',chosen)
    for w in weights:
        print(w['file'],'exact file',w['exact_file'],'exact contents',w['exact_contents'],w['arrays'],w['actual'][:16])
    for k in set(c)&set(f)&{'train','fit','hold','dev','steps','views','seed','weights','initial','parameters'}:assert c[k]==f[k],k
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
