"""Fixed no-search A variants at native 512 resolution. Two primary files, no model fitting."""
from fast_codec import *
from native_hints import NativeData,names,ROOT
from direct_a import memory_bound
from fit import save_text
from dna_detect import independent_net
import argparse,base64
PACK=HERE/'runs/fastNative'
TABLE=HERE/'tables/fastNative201/measures'
MODES=(('A','Three','Block','Fold'),('Slim','Aligned','BudgetBlock','BudgetFold'))
ALL=[key for group in MODES for key in group]

def save_bytes(dest,b):
    if dest.is_file():
        assert dest.read_bytes()==b
    else:
        tmp=dest.with_suffix('.writing')
        tmp.write_bytes(b);tmp.replace(dest)

def frames(net,x,c,control):
    core=c[0,0].cpu().numpy().astype(bool)
    side=fold.encode_fold(luma(x)[0,0].cpu().numpy(),core,fold.PROFILE)
    data={}
    for anchor,tri,box,wrapped in MODES:
        full=net.send(x,c,box)
        raw=separate(full)[0]
        sparse=net.send(x,c,tri)
        assert unwrap(sparse)[0]==raw
        mod=fold.wrap_fold(raw,side)
        assert len(full)==len(sparse)==len(mod)==len(raw)+1+side[-1]*6
        assert dimensions(raw)==(512,512)
        if control:
            assert net.send(x,c,anchor)==raw
            assert net.send(x,c,wrapped)==mod
        data.update({anchor:raw,tri:sparse,box:full,wrapped:mod})
    return data

def reconstructed(net,packets,control):
    for anchor,tri,box,wrapped in MODES:
        raw=packets[anchor];y=net.receive(raw)
        assert y.shape==(512,512) and np.isfinite(y).all()
        yield anchor,y
        for key in (tri,box,wrapped):
            buf=packets[key]
            if key==wrapped:
                base,side=fold.parts_fold(buf)
                offset,idx=fold.restore(side,y,fold.PROFILE)
            else:
                base,offset,idx=(unwrap if key==tri else separate)(buf)
            assert base==raw
            z=np.clip(y+offset,0.,255.)
            if control:assert np.array_equal(z,net.receive(buf))
            yield key,z

def save_vector(x):
    return base64.b64encode(x.astype('<f4').tobytes()).decode()

def mask(det,y,mu,sd):
    v=torch.as_tensor(y,device=DEVICE).round().clamp(0,255)[None,None].repeat(1,3,1,1)/255.
    logit=det((v-mu)/sd)[-1]
    assert logit.shape==(1,1,512,512) and torch.isfinite(logit).all()
    return np.flatnonzero((logit[0,0]>0).cpu().numpy()).tolist()

def load_frames(name):
    path=PACK/Path(name).stem
    doc=json.loads((path/'frames.json').read_text())
    assert doc['name']==name and doc['width']==.008 and doc['profile']==fold.PROFILE
    files={k:(path/(k+'.bin')).read_bytes()for k in ALL}
    assert doc['sha']=={k:sha(v)for k,v in files.items()}
    return files

@torch.no_grad()
def run(task):
    assert torch.are_deterministic_algorithms_enabled()
    if DEVICE=='cuda':memory_bound()
    db=NativeData()
    seq=names('train'if task=='verify'else 'test')
    if task in ['verify','encode']:
        net=Fast(ALL)
        assert net.width==.008
        for i,name in enumerate(seq):
            x,c,_=db.read([name])
            path=PACK/Path(name).stem
            f=path/'frames.json'
            if task=='encode' and f.is_file():
                load_frames(name)
                continue
            data=frames(net,x,c,task=='verify' or i==0)
            if task=='verify':
                assert [k for k,y in reconstructed(net,data,True)]==ALL
            else:
                path.mkdir(parents=True,exist_ok=True)
                for key,buf in data.items():save_bytes(path/(key+'.bin'),buf)
                save_text(f,dict(name=name,width=net.width,sha={k:sha(v)for k,v in data.items()},profile=fold.PROFILE))
                assert data==load_frames(name)
            if i%10==0 or i+1==len(seq):print(task,i+1,name,[len(q) for q in data.values()],flush=True)
        return
    assert task=='evaluate' and len(seq)==201
    # No annotations are opened until every file and its manifest have been verified.
    for name in seq:load_frames(name)
    net=Fast(['A'],decode_only=True)
    det=independent_net().to(DEVICE)
    mu=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]
    TABLE.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(ROOT/'gt.zip')as labels:
        for i,name in enumerate(seq):
            target=TABLE/(Path(name).stem+'.json');packets=load_frames(name)
            if target.is_file():
                prior=json.loads(target.read_text())
                assert prior['name']==name and all(prior['outputs'][k]['sha']==sha(v)for k,v in packets.items())
                continue
            content=labels.read(name);assert sha(content)==db.raw[name]['gt']
            with Image.open(io.BytesIO(content))as im:gt=np.asarray(im.convert('L'))>0
            x,c,_=db.read([name]);u=luma(x)[0,0].cpu().numpy()
            assert gt.shape==u.shape and gt.any()
            rows={};views=dict(reconstructed(net,packets,i==0))
            shared={}
            for anchor,tri,box,wrapped in MODES:
                raw,side=fold.parts_fold(packets[wrapped])
                y=views[anchor]
                _,sites=fold.restore(side,y,fold.PROFILE)
                sites=sites.astype(bool)|separate(packets[box])[2].astype(bool)|unwrap(packets[tri])[2].astype(bool)
                shared[anchor]=dict(where=np.flatnonzero(sites).tolist(),before=save_vector(y[sites]))
            for k,y in views.items():
                error=np.square(y.astype('f8')-u.astype('f8'))
                rows[k]=dict(sha=sha(packets[k]),size=len(packets[k]),brightness=sha(y.tobytes()),
                             target=save_vector(y[gt]),target_sse=float(error[gt].sum()),bg_sse=float(error[~gt].sum()),
                             dna=mask(det,y,mu,sd))
            save_text(target,dict(name=name,gt=np.flatnonzero(gt).tolist(),x=save_vector(u[gt]),outputs=rows,before=shared))
            if i%10==0 or i+1==len(seq):print('external reconstructed',i+1,name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['verify','encode','evaluate'])
    run(p.parse_args().task)
