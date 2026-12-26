"""Independent decoder for the saved frames and offline evaluation with GT."""
import sys,os,hashlib,json,csv
from pathlib import Path
import torch,numpy as np
from search import HERE,load_model,images,get_image,wire,MODE,Decoder,gray,write_csv,label,find_objects
from train import get_gt
@torch.no_grad()
def score(tag):
    out=HERE/tag
    cfg=json.loads((out/'config.json').read_text())
    net=load_model(cfg['source'])
    split=cfg['split']
    paths=images(split)
    if cfg['limit']:paths=paths[:cfg['limit']]
    trace=list(csv.DictReader((out/'trace.csv').open()))
    assert [r['name'] for r in trace]==[p.name for p in paths]
    tmp=out/f'decode-{os.getpid()}.bin'
    rows=[];objects=[]
    for i,(p,tr) in enumerate(zip(paths,trace)):
        f=(out/(p.stem+'.flx')).read_bytes()
        assert len(f)==int(tr['bytes']) and hashlib.sha256(f).hexdigest()==tr['sha']
        _,xhat,_=wire.decode(Decoder(net,f),f,MODE,tmp)
        _,_,head,z,y=wire.frame_unpack(f)
        im=get_image(p)[None].float().cuda()/255.
        err=(gray(im)-gray(xhat))**2
        assert np.isfinite(err).all()
        if cfg['steps']:
            assert abs(err.sum()-(float(tr['full0'])+float(tr['full_change']))) < max(.0003*err.sum(),1.)
        mask=get_gt(p)[0].numpy()
        lab,n=label(mask,np.ones((3,3)))
        rows.append(dict(group=tag,name=p.name,bytes=len(f),header=len(head)+wire.FRAME.size,
                         y=len(y),z=len(z),target_px=int(mask.sum()),target_sse=err[mask].sum(),
                         bg_sse=err[~mask].sum(),sha=tr['sha']))
        for j,sl in enumerate(find_objects(lab),1):
            picked=lab[sl]==j
            objects.append(dict(group=tag,name=p.name,object=j,pixels=int(picked.sum()),mse=err[sl][picked].mean()))
        if (i+1)%100==0:print('decoded',tag,i+1,flush=True)
    tmp.unlink(missing_ok=True)
    write_csv(out/'objects.csv',objects)
    write_csv(out/'images.csv',rows)
    db=lambda v:float(-10*np.log10(v/65025))
    tot=lambda k:sum(r[k] for r in rows)
    print('verified',tag,len(rows),len(objects),tot('bytes'),'bpp',tot('bytes')/8192/len(rows),
          'target',db(tot('target_sse')/tot('target_px')),'object',db(np.mean([r['mse'] for r in objects])),
          'bg',db(tot('bg_sse')/(len(rows)*65536-tot('target_px'))),flush=True)
if __name__=='__main__':score(sys.argv[1])
