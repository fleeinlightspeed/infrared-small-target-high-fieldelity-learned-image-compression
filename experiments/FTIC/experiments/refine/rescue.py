"""Try to repair missed predictions using D4 proposals at the encoder only."""
from search import HERE,BASE,wire,load_model,images,inputs,get_image,MODE,Decoder,F,luma,write_csv
from balance import Balance
import torch,json,hashlib,os
@torch.no_grad()
def run():
    out=HERE/'Rescue';out.mkdir(exist_ok=True)
    tmp=out/f'wire-{os.getpid()}.bin'
    net=load_model('Q')
    paths=images('test')
    old=inputs(paths,'test')
    extra=inputs(paths,'test',True)
    cfg=dict(source='Q',split='test',limit=0,steps=0,method='8 extra rounds on D4 proposals, original X frame size cap')
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    rows=[]
    for j,(p,(box,core),(box2,core2)) in enumerate(zip(paths,old,extra)):
        name=p.stem+'.flx'
        start=wire.now()
        cap=(HERE/'X'/name).read_bytes()
        f=cap
        added=core2&~core
        proposed=bool(added.any())
        meta=dict(measured=0,tries=0,edits=0)
        dd=dc=dec=0.
        if proposed:
            x=get_image(p)[None].float().cuda()/255.
            b,c=box.cuda(),core.float().cuda()
            task=Balance(net,x,b,c,tmp)
            assert task.frame==(BASE/'Q/eval_100'/name).read_bytes()
            assert wire.frame_unpack(cap)[3]==wire.frame_unpack(task.frame)[3]
            q,x0,_=wire.decode(Decoder(net,cap),cap,MODE,tmp)
            task.q,task.frame=q,cap
            primary=task.weights
            new=added.cuda().float()
            halo=F.max_pool2d(new,3,stride=1,padding=1)
            task.weights=2.*primary+(.8*new+.2*halo)[:,0]
            task.core=new[:,0]
            task.adjacent=F.max_pool2d(F.max_pool2d(new,16),3,stride=1,padding=1).bool()
            cand,yt,m=task.run(8,16,.30,.002,0)
            rec,x1,stats=wire.decode(Decoder(net,cand),cand,MODE,tmp)
            assert torch.equal(rec,yt)
            e0=(luma(x0)-luma(x)).square()
            e1=(luma(x1)-luma(x)).square()
            dd=float(((e1-e0)*primary).sum())
            dc=float(((e1-e0)*task.core).sum())
            dec=stats['dec_ms']; meta.update(measured=m['measured'],tries=m['tries'])
            if dc<0 and dd<=.02*float((e0*primary).sum()) and len(cand)<=len(cap):
                f=cand;meta['edits']=m['edits']
        elapsed=wire.now()-start
        (out/name).write_bytes(f)
        rows.append(dict(name=p.name,bytes=len(f),sha=hashlib.sha256(f).hexdigest(),seconds=elapsed,
            dec_ms=dec,base=len(cap),delta=len(f)-len(cap),proposed=int(proposed),primary_change=dd,
            extra_change=dc,**meta))
        if (j+1)%100==0:print(j+1,sum(r['edits']>0 for r in rows),flush=True)
    tmp.unlink(missing_ok=True)
    write_csv(out/'trace.csv',rows)
    print('OK',len(rows))
if __name__=='__main__':run()
