"""Single-image experiment on the L checkpoint without dataset files or annotations."""
import argparse
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault('CE_STRICT','1')
from base import DEVICE,torch,np,Image,find_objects,label,span,Model,luma,sha,F
import fit,paired,joint,local_z,roi_sga,gridstudy
import codec_env
import paired_budget  # Same solver with a 32-round option
from pack import Coder,write_indices
from pack_run import check_base,pack_one,score_prediction
from score import select

choices=('L','Z','Pair16','Pair32','LongZ','Mix','Gao','GaoFixed','GaoGrid','Li02','Li25','Switch')

class Single:
    def __init__(self,file,mask):
        self.name=file.stem+'.png'
        with Image.open(file)as im:
            self.dims=im.size
            if self.dims not in ((256,256),(512,512)) or im.mode not in ('L','RGB'):
                raise ValueError('Supply an 8-bit grayscale or RGB image of 256x256 or 512x512 pixels')
            a=np.asarray(im.convert('RGB'),dtype=np.uint8).copy()
        if self.dims==(512,512):
            # Follow native_hints.as_image. Scale on CPU before transferring to the GPU.
            self.x=(torch.from_numpy(a).float().permute(2,0,1).contiguous()[None]/255.).to(DEVICE)
            from native_hints import expand
        else:
            self.x=torch.from_numpy(a).to(DEVICE).float().permute(2,0,1).contiguous()[None]/255.
            expand=span
        if mask is None:
            from check_prediction import read_net
            # The verified project prompts were originally computed on CPU.
            model=read_net().cpu()
            mean=torch.tensor([.485,.456,.406])[None,:,None,None]
            std=torch.tensor([.229,.224,.225])[None,:,None,None]
            with torch.no_grad():
                logits=model((self.x.cpu()-mean)/std,True)[1]
                core=(F.interpolate(logits,self.dims,mode='bilinear',align_corners=False).sigmoid()>.5)[0,0].numpy()
        else:
            with Image.open(mask)as im:
                if im.size!=self.dims or im.mode not in ('L','1'):raise ValueError('Supply a same-sized grayscale binary prediction mask')
                a=np.asarray(im.convert('L'))
                if not set(np.unique(a)).issubset({0,1,255}):raise ValueError('Mask may contain only 0, 1, or 255')
                core=(a>0)
        box=np.zeros_like(core)
        for rows,cols in find_objects(label(core,np.ones((3,3)))[0]):
            box[expand(rows),expand(cols)]=True
        self.core=torch.from_numpy(core.copy()).to(DEVICE).float()[None,None]
        self.box=torch.from_numpy(box.copy()).to(DEVICE).float()[None,None]
    def read(self,names):
        assert names==[self.name]
        return self.x,self.core,self.box

@contextmanager
def private_workdir():
    # Only the temporary trial writers use these paths. Model files remain in place.
    modules=[fit,joint,local_z,roi_sga]
    original=[mod.HERE for mod in modules]
    with tempfile.TemporaryDirectory(prefix='ce_one_')as temporary:
        folder=Path(temporary)
        try:
            for module in modules:module.HERE=folder
            yield folder
        finally:
            for module,home in zip(modules,original):module.HERE=home

@torch.no_grad()
def large_integer(method,db,m,cd,pk):
    from native import Large
    pk.mkdir(parents=True,exist_ok=True)
    # Reuse a proposal if Mix needs it again within this invocation.
    cached=pk/'choice.json'
    if cached.exists():
        note=json.loads(cached.read_text())
        assert sha((pk/'candidate.bin').read_bytes())==note['raw']['sha']
        return pk,note
    x,c,b=db.read([db.name])
    frame,base=check_base(m,cd,x,c,b)
    _,z=m.enc(x,b)
    task=Large(m.net,x,b,c.bool(),cd.tmp)
    count=16 if method in ('Z','Pair16')else 32
    if method in ('Z','LongZ'):
        data,q,trace=task.run(count,16,.30,.002,0)
    else:
        assert method in ('Pair16','Pair32')
        data,q,trace=task.solve(count,12,6,6)
    saved,recon=cd.checked(q,z.round())
    assert task.frame==frame and data==saved and len(data)<=len(frame) and trace['tries']<=12
    pred=score_prediction(x,c,b,recon)
    assert pred['all_sse']<=1.01*base['all_sse']
    if pred['score']>base['score']:
        saved=frame
        pred={k:base[k]for k in pred}
    (pk/'candidate.bin').write_bytes(saved)
    raw=dict(step=count,sha=sha(saved),size=len(saved),stream='candidate.bin',dy=1.,zidx=0,**pred)
    note=dict(base=base,raw=raw)
    cached.write_text(json.dumps(note,allow_nan=False))
    return pk,note

def optimize(method,n,db,m,cd,folder,features):
    if method=='Mix':
        # Both proposals are independently encoded, then selected without annotations.
        a=optimize('Z',n,db,m,cd,folder,features)
        b=optimize('Pair16',n,db,m,cd,folder,features)
        return min((a,b),key=lambda p:(p[1]['raw']['score'],p[1]['raw']['size']))
    name=db.name
    pk=folder/'runs'/method/'packets'
    s=name[:-4]
    if db.dims==(512,512) and method in ('Z','Pair16','Pair32','LongZ'):
        return large_integer(method,db,m,cd,pk)
    if method=='Z':local_z.one(m,db,cd,name,method)
    elif method in ('Pair16','Pair32','LongZ'):joint.execute(m,db,cd,name,method,method,'test')
    elif method=='Switch':
        cfg=argparse.Namespace(arch='L',tag=method,method='project',steps=100,grid='0',split='test',
             fixed=True,whole=False,switch=True,estimator='sga',lam=.013*501,
             save='1,5,10,25,50,75,100',high=4.,low=.5,lr=.02,init=1.)
        f=roi_sga.trial(m,db,name,cfg);pack_one(m,cd,db,f,[],True)
    else:
        li=method.startswith('Li')
        grid=gridstudy.GRID if method=='GaoGrid' else [0]
        if method=='GaoGrid':n=2000
        cfg=argparse.Namespace(arch='L',tag=method,method=('li'if li else 'gao'),steps=n,mask='pred',start=0,n=1,
             grid=','.join(map(str,grid)),split='test',batch=1,lr=.005,lam=0.,log=200,
             save=gridstudy.STOPS if n==2000 else '1,5,10,25,50,75,100',high=40.,low=.25,
             rate_every=1,lock=False,fixed=method=='GaoFixed')
        if method=='Li02':cfg.li_bg=.2;cfg.high=8.;cfg.low=.05
        for k in grid:
            fit.run(m,db,[name],cfg,k,features)
            pack_one(m,cd,db,pk.parent/(s+f'_z{k:+d}.json'),[],True)
            if getattr(m,'replay_graphs',None):
                m.replay_graphs.clear();torch.cuda.empty_cache()
    records=[(p,json.loads(p.read_text()))for p in sorted(pk.glob('*_z*.json'))]
    return pk,select(records)

@torch.no_grad()
def write(dest,method,policy,rec,payload,cd,base):
    assert len(payload)==rec['size'] and sha(payload)==rec['sha']
    q,z,im,dy,idx=cd.decode(payload)
    assert dy==rec['dy']and idx==rec['zidx']
    assert payload==cd.encode(q,z,dy,idx,explicit=payload[:4]==b'CEL1')
    if policy=='cap':
        assert len(payload)<=base['size'] and rec['all_sse']<=base['all_sse']*1.01
    out=dest/(method+'_'+policy)
    height,width=im.shape[-2:]
    note=dict(method=method,kind=policy,bytes=len(payload),bpp=len(payload)*8/(height*width),height=height,width=width,
        sha=rec['sha'],base_bytes=base['size'],fallback=rec['sha']==base['sha'],
        step=rec['step'],dy=dy,zidx=idx,full_sse_ratio=rec['all_sse']/base['all_sse'],
        score_ratio=rec['score']/base['score'],device=DEVICE)
    out.with_suffix('.bin').write_bytes(payload)
    write_indices(out.with_suffix('.npz'),(q,z,dy,idx))
    gray=luma(im)[0,0].cpu().numpy()
    note['sha_luma']=sha(gray.astype('<f4').tobytes())
    np.save(out.with_suffix('.npy'),gray,allow_pickle=False)
    Image.fromarray(np.rint(gray).clip(0,255).astype('uint8')).save(out.with_suffix('.png'))
    out.with_suffix('.json').write_text(json.dumps(note,indent=2,allow_nan=False))
    print('verified',method,policy,len(payload),'bytes',round(note['bpp'],6),'bpp')
    return note

def run(file,output,methods,steps,mask):
    if len(set(methods))!=len(methods):raise ValueError('Provide each method only once')
    db=Single(file,mask)
    coder=Coder
    if db.dims==(512,512):
        if any(k not in ('L','Z','Pair16','LongZ','Pair32','Mix','Gao','Li02')for k in methods):
            raise ValueError('512x512 supports L, Z, Pair16, LongZ, Pair32, Mix, Gao and Li02')
        if steps!=100 and {'Gao','Li02'}.intersection(methods):
            raise ValueError('512x512 supports the tested 100-step paper configurations')
        from native import NativeCoder
        coder=NativeCoder
    output.mkdir(parents=True,exist_ok=False)
    m=Model('L');cd=coder(m)
    features=paired.Features().to(DEVICE)if any(k.startswith('Li')for k in methods)else None
    x,core,box=db.read([db.name])
    with torch.no_grad():base_stream,base=check_base(m,cd,x,core,box)
    if min(base['score'],base['all_sse'])<=0:raise ValueError('Exact reconstruction at baseline')
    base.update(step=0,dy=1.,zidx=0)
    results=[write(output,'L','base',base,base_stream,cd,base)]
    print(db.name,DEVICE,'predicted pixels',int(core.sum()),'prompt pixels',int(box.sum()),flush=True)
    with private_workdir()as temp:
        for method in methods:
            if method=='L':continue
            path,selected=optimize(method,steps,db,m,cd,temp,features)
            assert selected['base']['sha']==base['sha']
            variants=['raw']if method in ('Z','Pair16','Pair32','LongZ','Mix')else ['raw','cap']
            for kind in variants:
                record=selected[kind];data=(path/record['stream']).read_bytes()
                entry=write(output,method,kind,record,data,cd,base)
                if method in ('Z','Pair16','Pair32','LongZ','Mix'):
                    assert entry['bytes']<=base['size']and entry['full_sse_ratio']<=1.01
                entry['selected_from']=path.parent.name
                results.append(entry)
    detail=dict(filename=file.name,seed=fit.seed_for(db.name),input_digest=sha(file.read_bytes()),
                device=DEVICE,strict=torch.are_deterministic_algorithms_enabled(),environment=codec_env.current(),
                prompt='MSHNet CPU >0.5' if mask is None else 'provided binary prediction',
                core=int(core.sum()),box=int(box.sum()),files=results)
    (output/'summary.json').write_text(json.dumps(detail,indent=2,allow_nan=False))
    return detail
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('output',type=Path,help='A new folder to create for this run')
    p.add_argument('--methods',nargs='+',choices=choices,default=['Z'])
    p.add_argument('--steps',type=int,choices=[100,2000],default=100)
    p.add_argument('--mask',type=Path,help='Optional same-size binary prediction. Default is MSHNet')
    run(**vars(p.parse_args()))
