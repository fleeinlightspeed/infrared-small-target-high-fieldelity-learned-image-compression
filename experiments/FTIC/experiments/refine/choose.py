"""Use the local distortion to keep an earlier candidate if it beats a later one."""
import os,sys,torch,json,hashlib
from search import HERE,BASE,load_model,images,inputs,get_image,wire,MODE,Decoder,write_csv,luma,F

@torch.no_grad()
def choose():
    tag='W'
    out=HERE/tag;out.mkdir(exist_ok=True)
    scratch=out/f'wire-{os.getpid()}.bin'
    net=load_model('Q');paths=images('test')
    maps=inputs(paths,'test')
    cfg=dict(source='Q',split='test',limit=0,steps=0,method='pick Q/V/T using predicted distortion under Q limit')
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    rows=[]
    for i,(p,(box,core)) in enumerate(zip(paths,maps)):
        x=get_image(p)[None].float().cuda()/255.
        box,c=box.cuda(),core.cuda().float()
        start=wire.now()
        weights=(.8*c+.18*F.max_pool2d(c,3,stride=1,padding=1)+.02*box)[:,0]+.002
        name=p.stem+'.flx'
        original=(BASE/'Q/eval_100'/name).read_bytes()
        choices={'Q':original,'V':(HERE/'V'/name).read_bytes(),'T':(HERE/'T'/name).read_bytes()}
        best=None
        seen=set()
        for key,f in choices.items():
            assert len(f)<=len(original)
            if f in seen:continue
            seen.add(f)
            q,im,st=wire.decode(Decoder(net,f),f,MODE,scratch)
            d=float(((luma(im)-luma(x)).square()*weights).sum())
            if key=='Q':base=q;d0=d
            if best is None or (d,len(f))<best[:2]:best=(d,len(f),key,f,st['dec_ms'],int((q!=base).sum()))
        d,n,key,f,dec_ms,edits=best
        elapsed=wire.now()-start
        (out/name).write_bytes(f)
        rows.append(dict(name=p.name,bytes=n,sha=hashlib.sha256(f).hexdigest(),seconds=elapsed,
            dec_ms=dec_ms,base=len(original),delta=n-len(original),edits=edits,measured=len(seen),tries=0,
            selected=key,objective_change=d-d0))
        if (i+1)%100==0:print('chosen',i+1,flush=True)
    scratch.unlink(missing_ok=True)
    write_csv(out/'trace.csv',rows)
    print('OK',tag,len(rows),flush=True)
if __name__=='__main__':choose()
