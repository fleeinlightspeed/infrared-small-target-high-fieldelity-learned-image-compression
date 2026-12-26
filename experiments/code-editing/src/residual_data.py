"""Independent cache of decoded luminance and actual payloads. No labels are read."""
from pack_run import *
from plain_edit import indices,synth
from direct_a import memory_bound
from correction_data import Train,sequence
from anchor_stream import pack_side,unpack_side,wrap,unwrap

ROOT=HERE/'runs/extraA'
CACHED=HERE/'scratch/extraA'
def store_image(path,arr):
    tmp=path.with_suffix('.part')
    with tmp.open('wb')as f:np.save(f,arr,allow_pickle=False)
    tmp.replace(path)
def packinfo(side,shape,kind):
    values,where=unpack_side(side,shape,kind)
    return dict(side_bytes=len(side),anchors=int(where.sum()),nonzero=int(np.count_nonzero(values)),components=side[-1],sha_side=sha(side))
def frame(source,stem,kind,phase,ref):
    data=(source/(stem+f'_{kind}.bin')).read_bytes()
    if phase=='test':
        original,r,m=unwrap(data)
        assert original==ref
    else:r,m=unpack_side(data,(256,256),kind)
    return data,r,m
def read_cached(phase,name):
    out=ROOT/phase;s=name[:-4]
    meta=json.loads((out/(s+'.json')).read_text())
    assert meta['name']==name and meta['split']==phase
    file=CACHED/phase/(s+'.npy')
    y=np.load(file,allow_pickle=False)
    assert y.shape==(256,256)and y.dtype==np.float32 and sha(y.tobytes())==meta['recon']
    ref=(HERE/'runs/originalA/packets'/(s+'.bin')).read_bytes()if phase=='test'else None
    if ref:assert sha(ref)==meta['reference']
    results={}
    for k in (1,3):
        raw,d,m=frame(out,s,k,phase,ref)
        assert sha(raw)==meta[str(k)]['sha'] and len(raw)==meta[str(k)]['bytes']
        assert meta[str(k)]['anchors']==int(m.sum())
        results[k]=(d,m)
    return y,results,meta
@torch.no_grad()
def populate(split,start,n):
    if DEVICE=='cuda':memory_bound()
    assert torch.are_deterministic_algorithms_enabled()
    all_names=sequence(split)
    assert 0<=start<start+n<=len(all_names)
    db=Train()if split=='train'else Images()
    model=Model('A')
    codec=Coder(model)
    out=ROOT/split;cache=CACHED/split
    for path in (out,cache):path.mkdir(exist_ok=True,parents=True)
    hist=[]
    for i,name in enumerate(all_names[start:start+n],start):
        stem=name[:-4];file=out/(stem+'.json')
        if file.exists():
            read_cached(split,name)
            continue
        t=now()
        x,c,b=db.read([name])
        u=luma(x)[0,0].cpu().numpy()
        mask=c[0,0].cpu().numpy().astype(bool)
        q,r=indices(model,x,b)
        fast=synth(model,q,r)
        y=luma(fast)[0,0].cpu().numpy()
        ref=None;delta=0.
        # All test frames use a fresh encode and an independent actual range decode.
        # Training can use exactly quantized symbols. Check a fixed subset of these.
        audit=split=='test'or i<16 or i%32==0
        if audit:
            ref,recon=codec.checked(q,r)
            if split=='test':
                assert ref==(HERE/'runs/originalA/packets'/(stem+'.bin')).read_bytes()
            recv=luma(recon)[0,0].cpu().numpy()
            delta=float(np.abs(y-recv).max())
            assert delta<.051
        else:recv=y
        result=dict(split=split,name=name,reference=sha(ref)if ref else None,reference_bytes=len(ref)if ref else 0,
                    pred=int(mask.sum()),recon=sha(recv.tobytes()),fast_delta=delta,audited=audit)
        for k in (1,3):
            side=pack_side(u-y,mask,k)
            raw=wrap(ref,side,k)if split=='test'else side
            (out/(stem+f'_{k}.bin')).write_bytes(raw)
            evidence,d,active=frame(out,stem,k,split,ref)
            assert np.all(mask[active.astype(bool)]) and raw==evidence
            info=packinfo(side,y.shape,k)
            result[str(k)]=dict(sha=sha(raw),bytes=len(raw),**info)
        assert result['1']['components']==result['3']['components']
        store_image(cache/(stem+'.npy'),recv)
        result['elapsed']=now()-t
        save_text(file,result)
        hist.append(result)
        if (i+1)%16==0 or i==start or i+1==start+n:
            print('prepared A',split,i+1,'of',len(all_names),'avg',round(sum(r['elapsed']for r in hist)/len(hist),3),
                  'max float error',max(r['fast_delta']for r in hist),'peak',torch.cuda.max_memory_allocated()//2**20 if DEVICE=='cuda'else 0,flush=True)
    print('prepared',split,start,n,'no annotations',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['train','test'])
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--n',type=int,required=True)
    populate(**vars(p.parse_args()))
