"""Re-score first-generation archival decisions after enforcing the per-image limit.

No claims of new encoding here. These logs contain sizes, SSE and edit counts.
We score the stored output if it fits, otherwise its own L record. Same names
and L statistics across experiments are checked and recorded.
"""
from report import ROOT,read,save_csv,vector,ratio
import json,sys
import numpy as np
import hashlib
def run():
    src=ROOT/'assets/history'
    results=[]
    files=sorted(src.glob('**/validation.json'))+sorted(src.glob('*/test32.json'))
    for z in files:
        rows=read(z)
        methods=list(dict.fromkeys(r['method'] for r in rows))
        assert 'L' in methods
        folder=str(z.parent.relative_to(src))
        base=[r for r in rows if r['method']=='L']
        assert len(base)==32 and len(set(r['name'] for r in base))==32
        series=hashlib.sha256(json.dumps([(r['name'],r['size'],r['target'],r['sse']) for r in base]).encode()).hexdigest()
        for m in methods:
            other=[r for r in rows if r['method']==m]
            assert [(r['name'],r['target']) for r in base]==[(r['name'],r['target']) for r in other]
            if m=='L':continue
            fixed=[r if r['size']<=l['size'] else l for l,r in zip(base,other)]
            a,b,c=[vector(g) for g in (base,other,fixed)]
            raw=ratio(a.sum(),b.sum());guard=ratio(a.sum(),c.sum())
            keep=sum(r['size']<=l['size'] for l,r in zip(base,other))
            results.append(dict(run=folder,method=m,n=32,raw_gain=raw,over=32-keep,
                                guarded_gain=guard,total_bytes=sum(r['size'] for r in fixed),
                                l_bytes=sum(r['size'] for r in base),improved=int(sum(c<a)),
                                same=int(sum(c==a)),worse=int(sum(c>a)),group_sha=series))
    save_csv(ROOT/'early32_guarded.csv',results)
    print('archived decisions',len(results),'same L series',len(set(r['group_sha'] for r in results)))
    for r in results:
        if (r['method']=='S16' and r['run'] in ['pilot/test32','large/test32','continue100/test32_100','online2/control/test32','online2/B/test32','online2/RL/test32']) or r['method'] in ('init32','rl32','rl4'):
            print('{run} {method} {raw_gain:+.3f} over {over} guarded {guarded_gain:+.3f} {improved}/{same}/{worse}'.format(**r))
if __name__=='__main__': run()

