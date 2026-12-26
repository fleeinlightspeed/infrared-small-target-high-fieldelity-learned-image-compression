"""Construct fixed FB21 frames from previously verified A bytes. GT opened only after encoding."""
from residual_eval import *
from block_stream import attach,separate,block_side

def chosen():
    doc=json.loads((ROOT/'block_fit/fit.json').read_text())
    assert doc['n']==663 and doc['limit']==doc['limits'][int(np.argmin(doc['scores']))]
    return doc['limit']

@torch.no_grad()
def encode(split,start,n):
    if DEVICE=='cuda':memory_bound()
    db=Images();limit=chosen()
    mode='test'if split=='ordinary'else 'matched'
    path=ROOT/mode
    save=ROOT/('block_'+mode)
    save.mkdir(exist_ok=True)
    state=sequence('test')
    assert n>=1 and 0<=start<start+n<=len(state)
    for i,name in enumerate(state[start:start+n],start):
        s=name[:-4]
        x,c,_=db.read([name])
        info=json.loads((path/(s+'.json')).read_text())
        buf=(path/(s+'_3.bin')).read_bytes()
        base,_,_=unwrap(buf)
        y=np.load(CACHED/mode/(s+'.npy'),allow_pickle=False)
        assert info['name']==name and sha(y.tobytes())==info['recon']
        assert info['fast_delta']==0.,(name,info['fast_delta'])
        assert sha(base)==info['reference'if mode=='test'else 'base']
        # y is identical to the parallel synthesis from the encoder in this run.
        error=luma(x)[0,0].cpu().numpy()-y
        side=block_side(error,c[0,0].cpu().numpy(),limit)
        raw=attach(base,side)
        a,r,m=separate(raw)
        assert a==base and len(raw)==len(buf)
        target=save/(s+'.bin')
        if target.is_file():assert target.read_bytes()==raw
        else:target.write_bytes(raw)
        assert separate(target.read_bytes())[0]==base
        save_text(save/(s+'.json'),dict(name=name,limit=limit,reference=sha(base),sha=sha(raw),count=int(m.sum()),num=side[-1]))
        if i%96==0:print('one pass',mode,i+1,name,len(raw),flush=True)
    print('all blocks fixed without labels',mode,start,n,flush=True)

@torch.no_grad()
def assess_blocks(split,start,n):
    if DEVICE=='cuda':memory_bound()
    limit=chosen();db=Images();labels=Labels()
    mode='test'if split=='ordinary'else 'matched'
    save=ROOT/('block_'+mode)
    detectors={'msh':Secondary(),'dna':Independent()}
    out=HERE/'tables/residual664'/('block_'+split)
    out.mkdir(exist_ok=True,parents=True)
    begin=now()
    for j,name in enumerate(sequence('test')[start:start+n],start):
        s=name[:-4]
        file=out/(s+'.json')
        if file.exists():
            old=json.loads(file.read_text());assert old['name']==name and old['limit']==limit
            continue
        buf=(save/(s+'.bin')).read_bytes()
        meta=json.loads((save/(s+'.json')).read_text())
        assert sha(buf)==meta['sha']and meta['limit']==limit
        base,r,m=separate(buf)
        assert sha(base)==meta['reference']
        y=np.load(CACHED/mode/(s+'.npy'),allow_pickle=False)
        verify=json.loads((ROOT/mode/(s+'.json')).read_text())
        assert sha(y.tobytes())==verify['recon']
        assert sha(base)==verify['reference'if mode=='test'else 'base']
        recon=torch_y(y+r).clamp(0.,255.)
        x,_,_=db.read([name])
        u=luma(x)[0,0].cpu().numpy()
        gt=labels.get(name);cuts=bounds(gt)
        sites=m.astype(bool)
        a=analyze_view(recon,detectors,meta['sha'],len(buf),gt,u,cuts)
        save_text(file,dict(name=name,limit=limit,mode=mode,original=as_b64(u[sites],'<f4'),before=as_b64(y[sites],'<f4'),output=a))
        if (j+1)%32==0 or j==start or j+1==start+n:print('decoded block',split,j+1,round(now()-begin,3),flush=True)
    print('completed block evaluation',split,start,n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['encode','evaluate'])
    p.add_argument('split',choices=['ordinary','matched'])
    p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,default=664)
    a=p.parse_args()
    assert torch.are_deterministic_algorithms_enabled()
    (encode if a.task=='encode'else assess_blocks)(a.split,a.start,a.n)
