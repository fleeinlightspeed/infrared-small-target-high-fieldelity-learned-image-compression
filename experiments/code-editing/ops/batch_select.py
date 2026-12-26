"""Allocate a fixed total number of transmitted bytes, without loading any labels.

Each item in a group is a complete, already tested bitstream. A group corresponds to
one input image. The local and pooled variants have identical admissibility tests,
except for the scope over which the byte sum is limited. No training or tuning.
"""
from pathlib import Path
from itertools import product
import argparse,hashlib,json,math,random
import numpy as np
root=Path(__file__).resolve().parents[1]
run=root/'runs'
def frontier(items):
    good=[];best=math.inf
    for opt in sorted(items,key=lambda it:(it['size'],it['score'])):
        if opt['score']<best:
            best=opt['score'];good.append(opt)
    assert good
    return good

def optimize(groups,max_bytes):
    """Exact integer-capacity dynamic program on the per-frame Pareto frontiers."""
    levels=[frontier(items)for items in groups]
    smallest=sum(items[0]['size']for items in levels)
    capacity=min(max_bytes-smallest,sum(q[-1]['size']-q[0]['size'] for q in levels))
    assert capacity>=0
    # Entry j stores the least total predicted SSE for exactly j extra bytes.
    cost=np.array([0.0]);back=[]
    for choices in levels:
        offsets=[item['size']-choices[0]['size'] for item in choices]
        last=min(capacity,len(cost)-1+offsets[-1])
        after=np.full(last+1,np.inf)
        assert len(choices)<65535
        chosen=np.zeros(last+1,dtype=np.uint8 if len(choices)<=255 else np.uint16)
        for j,(offset,item) in enumerate(zip(offsets,choices)):
            if offset>last:break
            width=min(len(cost),last+1-offset)
            active=slice(offset,offset+width)
            score=cost[:width]+item['score']
            keep=score<after[active]
            chosen[active][keep]=j
            np.minimum(after[active],score,out=after[active])
        back.append(chosen)
        cost=after
    position=int(cost.argmin());answer=[];opt=float(cost[position])
    for choices,record in reversed(list(zip(levels,back))):
        item=choices[int(record[position])]
        answer.append(item);position-=item['size']-choices[0]['size']
    answer.reverse()
    assert position==0 and sum(a['size']for a in answer)<=max_bytes
    assert sum(a['score']for a in answer)==opt
    return answer

def test():
    rng=random.Random(20261226)
    for i in range(400):
        groups=[[dict(size=rng.randrange(1,9),score=rng.randrange(0,6)/2)for _ in range(rng.randrange(1,6))]for _ in range(rng.randrange(1,7))]
        cap=sum(min(q['size']for q in g)for g in groups)+rng.randrange(30)
        def sumcost(p):return sum(a['score']for a in p),sum(a['size']for a in p)
        expect=min((s,b)for s,b in map(sumcost,product(*groups)) if b<=cap)
        assert sumcost(optimize(groups,cap))==expect
    print('exact pooled selection matched exhaustive enumeration on 400 cases')

def options(name,tags,arch):
    key=name[:-4];base=None;all_options=[]
    def take(item,t,source):
        data={k:item[k]for k in ('sha','size','all_sse','score')}
        assert all(math.isfinite(float(data[a]))for a in ('all_sse','score'))
        filename=item.get('stream',key+'_base.bin')
        assert Path(filename).name==filename and filename.startswith(key+'_')
        blob=(run/t/'packets'/filename).read_bytes()
        assert len(blob)==item['size'] and hashlib.sha256(blob).hexdigest()==item['sha']
        return dict(**data,source=source,tag=t,name=name,stream=filename,step=item.get('step',0),
                    zidx=item.get('zidx',0),dy=item.get('dy',1.))
    for t in tags:
        entries=sorted((run/t/'packets').glob(key+'_z*.json'))
        assert entries
        for f in entries:
            record=json.loads(f.read_text())
            cfg=record['config']
            assert cfg['split']=='test'and cfg['tag']==t and cfg['arch']==arch and record['name']==name
            assert len(entries)==len(cfg.get('grid','0').split(','))
            a=take(record['base'],t,'base')
            if base is None:base=a
            assert all(a[k]==base[k]for k in ('sha','size','score','all_sse'))
            for item in record['trial']:
                r=take(item,t,t)
                if r['all_sse']<=1.01*base['all_sse']:all_options.append(r)
    return [base]+all_options

def choose(arch,methods,n):
    assert arch in ('B','L')
    names=(root/'inputs/test.txt').read_text().splitlines()[:n]
    assert n==len(set(names))
    groups=[options(name,methods,arch)for name in names]
    anchors=[g[0]for g in groups]
    cap=sum(a['size']for a in anchors)
    definitions={k:[k]for k in methods}
    papers=[k for k in methods if k!='Zlocal']
    definitions['papers']=papers
    if 'Zlocal'in methods:definitions['papers_Z']=methods
    out={'base':anchors}
    for key,sub in definitions.items():
        if key=='Zlocal':
            # Z already emits one constrained feasible frame per image.
            out[key]=[next(x for x in g if x['source']==key)for g in groups]
            assert all(x['size']<=a['size']for x,a in zip(out[key],anchors))
            continue
        filtered=[[x for x in g if x['source']in ['base',*sub]]for g in groups]
        local=[min((x for x in q if x['size']<=q[0]['size']),key=lambda x:(x['score'],x['size']))for q in filtered]
        pooled=optimize(filtered,cap)
        assert sum(x['score']for x in pooled)<=sum(x['score']for x in local)+1e-7
        out[key+'_frame']=local;out[key+'_batch']=pooled
    return dict(arch=arch,tags=methods,n=n,max_bytes=cap,decisions=out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('table',nargs='?')
    p.add_argument('arch',nargs='?',choices=['L','B'])
    p.add_argument('n',nargs='?',type=int)
    p.add_argument('tags',nargs='*')
    a=p.parse_args()
    if not a.table:test()
    else:
        assert a.tags and a.table.isalnum() and all(t.replace('_','').isalnum()for t in a.tags)
        table=root/'tables'/a.table
        table.mkdir(exist_ok=True)
        dest=table/'allocations.json'
        state=choose(a.arch,a.tags,a.n)
        if dest.exists():assert state==json.loads(dest.read_text())
        else:dest.write_text(json.dumps(state,allow_nan=False))
        anchors=state['decisions']['base']
        for k,selected in state['decisions'].items():
            print(k,'bytes',sum(x['size']for x in selected),'over',sum(t['size']>b['size']for t,b in zip(selected,anchors)),
                  'score',round(sum(x['score']for x in selected),1))
