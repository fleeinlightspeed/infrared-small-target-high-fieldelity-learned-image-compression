"""Assert the exact schedule and initial point of a pair of single-stage fits."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def load(arm):
    d=ROOT/'runs'/arm/'fit'
    orders=json.loads((d/'orders.json').read_text())
    meta=json.loads((d/'config.json').read_text())
    log=[json.loads(l) for l in (d/'metrics.jsonl').read_text().splitlines()]
    assert len(log)==len(orders)==meta['args']['epochs']+1
    assert log[0]['tensor_sha']==meta['init_tensor_sha']
    assert log[-1]['sha']==hashlib.sha256((d/'final.pt').read_bytes()).hexdigest()
    assert all(x['order_sha']==hashlib.sha256(json.dumps(o).encode()).hexdigest() for x,o in zip(log,orders))
    assert all(sorted(i for ix,k,v in e for i in ix)==list(range(583)) for e in orders[1:])
    return meta,log,orders
def compare(a,b):
    x,p,e=load(a)
    y,q,f=load(b)
    assert all(x[k]==y[k] for k in ['fit','hold','split','bank'])
    print(a,b,'init equal',x['init_tensor_sha']==y['init_tensor_sha'],'order equal',e==f,
          'updates',p[-1]['updates'],q[-1]['updates'],'seconds',p[-1]['seconds'],q[-1]['seconds'])
    return e==f
if __name__=='__main__':
    assert compare(*sys.argv[1:])
