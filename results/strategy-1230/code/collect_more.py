"""Collect comparable native-resolution single-edit tables for the two extra datasets."""
from pathlib import Path
import json,time,sys,hashlib,io
import numpy as np
import torch
from PIL import Image

import base
from base import DEVICE,Model
from action_bank import apply_moves,regions,quadratic
from template_world import load_templates,convolutional_gradient
from dynamic_geometry import block_header,propose_blocks,bit_count
from dynamic_feedback import project
from impulse import pad_support,pack_support
from seq_reinforce import prepare
from search_student import ftic_state
from search import luma
from train_direct import digest
from external_dynamic import predict,tensor,mask,ExternalImages
from live_response import load_msh,WEIGHT,SOURCE
from split_audit import ROOT,path_pair,read,sha
from collect_dynamic import write

DEST=ROOT/'additional'
DETECTOR=Path('/FLIC/ce-thu-hit-1226/cache')

def atomic(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False))
    tmp.replace(p)
def row_key(k):return k.replace('_train/','_')
@torch.no_grad()
def collect_image(net,s,h,templates,mask_callback,chunk):
    corr=net.tca(h,s.q)[2]
    gray=luma(s.image)
    err=luma(net.g_s(s.q+.5*corr.tanh()).clamp(0.,1.))-gray
    masks=regions(s)
    grad=convolutional_gradient(err,masks,templates[0])
    act=propose_blocks(net,s,grad,128,16)
    header=block_header(s.q,act['ids'],act['delta'])
    actions={k:v[None] for k,v in act.items()}
    support=pad_support([pack_support(err,masks)])
    pred,_=project(support,actions,header[None],templates,side=s.q.shape[-1])
    pred['initial']=(masks*err[:,None].square()).sum((2,3))
    initial=bit_count(net,s)
    sel=act['valid'].nonzero().flatten()
    assert act['ids'][sel].unique().numel()==len(sel)
    diffs=err.new_zeros((len(act['ids']),*err.shape[1:]))
    rates=err.new_zeros((len(diffs),))
    eye=torch.eye(len(diffs),device=DEVICE)
    for ix in sel.split(chunk):
        if not len(ix):continue
        q=apply_moves(s.q,act,eye[ix])
        mu,sd,corr=net.tca(h.expand(len(q),-1,-1,-1),q)
        rec=net.g_s(q+.5*corr.tanh()).clamp(0,1)
        diffs[ix]=luma(rec)-gray-err
        rates[ix]=bit_count(net,s._replace(q=q,mu=mu,sigma=sd))-initial
    measured=quadratic(err,diffs,masks)
    torch.testing.assert_close(measured['initial'],pred['initial'][0],rtol=2.e-5,atol=1.e-3)
    measured.update(act,rate=rates,area=masks.sum((2,3))[0],base_rate=initial)
    measured.update({'est_'+k:pred[k][0] for k in ('gram','linear','rate','initial')})
    # Deferred read: GT cannot affect the proposals, measurements or observed features.
    gt=mask_callback()
    measured.update({'gt_'+k:v for k,v in quadratic(err,diffs,gt).items()})
    measured['gt_area']=gt.sum().view(1)
    return measured

@torch.no_grad()
def check_256(model,templates):
    from policy_data import train_images,train_labels,label
    name=read(Path('serial-1229/clean_cache/config.json'))['fit'][0]
    ref=torch.load(Path('serial-1229/clean_cache/train')/Path(name).with_suffix('.pt'),map_location=DEVICE,weights_only=True)
    s,_,h=prepare(model,train_images(),name)
    masks=train_labels(Path('overnight-1227/masks'))
    result=collect_image(model.net,s,h,templates,lambda:label(masks,name),16)
    assert set(result)==set(ref)
    for k,v in ref.items():
        assert v.shape==result[k].shape and v.dtype==result[k].dtype,(k,v.shape,v.dtype,result[k].shape,result[k].dtype)
        if k not in ('rate','linear','gram','gt_linear','gt_gram') or v.is_floating_point() is False:
            torch.testing.assert_close(result[k],v,rtol=1.e-5,atol=1.e-4)
        elif ref['valid'].all():
            torch.testing.assert_close(result[k],v,rtol=2.e-5,atol=3.e-4)
    print('256 reference table checked',name,int(ref['valid'].sum()),flush=True)

def main():
    assert __debug__ and DEVICE=='cuda'
    meta=read(ROOT/'splits.json')
    assert not meta['summary']['NUDT_collisions']
    assert len(meta['added'])==1023
    names=[row_key(k) for k in meta['added']]
    assert len(names)==len(set(names))
    row=next(r for r in read(Path('overnight-1227/frozen.json')) if r['name']=='C16')
    for key in ('templates','world_weights'):assert digest(Path(row[key]))==row[key+'_sha256']
    templates=load_templates(row['templates'],row['world_weights'],DEVICE)
    inputs=Path('inputs/native')
    model=Model('L')
    check_256(model,templates)
    detector=load_msh(DETECTOR,base,base.torch_data)
    ext=ExternalImages(inputs)
    for name in (inputs/'train.txt').read_text().splitlines():
        assert predict(detector,ext.raw.read(name))==ext.hints[name]
    print('MSHNet inputs checked',flush=True)
    dest=DEST/'train'
    dest.mkdir(parents=True,exist_ok=True)
    config=dict(fit=names,hold=[],selection=digest(ROOT/'splits.json'),detector=WEIGHT,network=SOURCE,
                reference=row,chunk=8,side=512,
                sources={m:digest(Path(sys.modules[m].__file__)) for m in
                         ('__main__','split_audit','action_bank','dynamic_geometry','live_response',
                          'dynamic_feedback','template_world','external_dynamic','models.flic','models.tca')})
    cfg=DEST/'config.json'
    if cfg.is_file():assert read(cfg)==config
    else:atomic(cfg,config)
    start=time.monotonic()
    hashes={}
    rows=[]
    for i,key in enumerate(meta['added']):
        group,n=key.split('/')
        d=group.split('_')[0]
        img,gt=path_pair(d,n)
        raw=img.read_bytes()
        record=meta['files'][key]
        assert sha(raw)==record['raw']
        def label():
            data=gt.read_bytes()
            assert sha(data)==record['ground']
            with Image.open(io.BytesIO(data)) as im:m=np.array(im.convert('L'))>0
            assert m.shape==(512,512) and m.sum()==record['gt_pixels']
            return torch.from_numpy(m)[None,None].to(DEVICE)
        file=dest/Path(names[i]).with_suffix('.pt')
        if not file.exists():
            hint=predict(detector,raw)
            core,box,_=mask(hint['indices'])
            x=tensor(raw).to(DEVICE)
            s,r=ftic_state(model,x,core.to(DEVICE),box.to(DEVICE))
            z=r+model.med
            h=torch.cat([model.net.h_mean_s(z),model.net.h_scale_s(z)],1)
            result=collect_image(model.net,s,h,templates,label,8)
            write(result,file)
        else:result=torch.load(file,weights_only=True,map_location='cpu')
        assert int(result['gt_area'])==record['gt_pixels']
        hashes['train/'+file.name]=digest(file)
        rows.append(dict(name=names[i],predicted=int(result['area'][0]),gt=int(result['gt_area']),
                         valid=int(result['valid'].sum())))
        if i<2 or (i+1)%16==0 or i+1==len(names):
            print(i+1,'/',len(names),key,'valid',rows[-1]['valid'],'elapsed',
                  round(time.monotonic()-start,1),'peak_mib',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert len(hashes)==len(names)
    atomic(DEST/'hashes.json',hashes)
    atomic(DEST/'coverage.json',rows)
    print('done',len(names),'no hint',sum(r['valid']==0 for r in rows),flush=True)
if __name__=='__main__':
    with torch.no_grad():main()
