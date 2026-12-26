"""Form packets before any GT is opened. Test images with no decisions based on GT."""
import sys,os,time,hashlib,json,torch
from search import HERE,BASE,Search,load_model,images,inputs,get_image,wire,MODE,Decoder,write_csv

@torch.no_grad()
def run(source,tag,split,limit=0,steps=8,k=16,price=.30,full_weight=.002,allow=0,extra=0):
    out=HERE/tag
    out.mkdir(exist_ok=True)
    scratch=out/f'wire-{os.getpid()}.bin'
    net=load_model(source)
    paths=images(split)
    maps=inputs(paths,split,extra)
    cfg=dict(source=source,split=split,limit=limit,steps=steps,k=k,price=price,full_weight=full_weight,allow=allow,extra=extra)
    print(cfg,flush=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    rows=[]
    for i,(p,(roi,core)) in enumerate(zip(paths,maps)):
        x=get_image(p)[None].float().cuda()/255.
        roi,core=roi.cuda(),core.cuda()
        start=wire.now()
        task=Search(net,x,roi,core,scratch)
        if split=='test' and not extra and source=='Q':
            assert task.frame==(BASE/source/'eval_100'/f'{p.stem}.flx').read_bytes(),p
        f,cand,m=task.run(steps,k,price,full_weight,allow)
        elapsed=wire.now()-start
        dest=out/f'{p.stem}.flx'
        dest.write_bytes(f)
        f=dest.read_bytes()
        rec,xhat,stats=wire.decode(Decoder(net,f),f,MODE,scratch)
        assert torch.equal(rec,cand) and len(f)<=m['base']+allow,p
        rows.append(dict(name=p.name,bytes=len(f),sha=hashlib.sha256(f).hexdigest(),seconds=elapsed,
            dec_ms=stats['dec_ms'],**m))
        if i<2 or (i+1)%20==0:
            print(i+1,'seconds',round(sum(r['seconds'] for r in rows)/len(rows),3),'peak GB',torch.cuda.max_memory_allocated()/1e9,'edited',sum(r['edits']>0 for r in rows),'core gain',round(-sum(r['core_change'] for r in rows)/max(1.,sum(r['core0'] for r in rows)),4),flush=True)
        if i+1==limit:break
    scratch.unlink(missing_ok=True)
    write_csv(out/'trace.csv',rows)
    print('OK',tag,len(rows),flush=True)
if __name__=='__main__':
    a=sys.argv[1:]
    run(*a[:3],*[t(v) for t,v in zip([int,int,int,float,float,int,int],a[3:])])
