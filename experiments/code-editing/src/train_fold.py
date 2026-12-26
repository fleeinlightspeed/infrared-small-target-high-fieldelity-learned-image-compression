"""Estimate a small periodic MMSE correction from predicted areas in the training split."""
from fold_stream import *
from train_block import ROOT,FOLDER,Path,Image,zipfile,json,zlib,hashlib
import time
STEPS={1:range(2,13),2:range(1,10),3:range(1,7),4:range(1,5)}
def get_train():
    mask=json.loads(zlib.decompress((ROOT/'inputs/correction/train_predictions.z').read_bytes()))
    names=(ROOT/'inputs/train.txt').read_text().splitlines()
    assert names==list(mask) and len(names)==663
    groups={(b,edge):[]for b in STEPS for edge in (False,True)}
    errors=[];t0=time.perf_counter()
    with zipfile.ZipFile(ROOT/'inputs/correction/train.zip')as z:
        for j,name in enumerate(names):
            s=name[:-4]
            with z.open(name)as fd,Image.open(fd)as im:p=np.asarray(im.convert('RGB')).astype('f')/255.
            x=((.299*p[:,:,0]+.587*p[:,:,1])+.114*p[:,:,2])*255.
            y=np.load(ROOT/'scratch/extraA/train'/(s+'.npy'),allow_pickle=False)
            verified=json.loads((FOLDER/'train'/(s+'.json')).read_text())
            assert hashlib.sha256(y.tobytes()).hexdigest()==verified['recon']
            c=np.zeros(x.shape,bool);c.flat[mask[name]]=True
            assert c.sum()==verified['pred']
            errors.append(((x[c].astype(float)-y[c].astype(float))**2).sum())
            for (b,edge),a in groups.items():
                marked=np.zeros_like(c)
                for pos in locations(x,c,b,edge):
                    u,v=(GRID[b]+pos).T
                    ok=(u>=0)&(u<256)&(v>=0)&(v<256)
                    marked[u[ok],v[ok]]=True
                p=marked&c
                a.append(np.stack([x[p],y[p],np.full_like(y[p],j)],1).astype(float))
            if not j%160:print(j+1,round(time.perf_counter()-t0,3),flush=True)
    return groups,np.asarray(errors)
def train():
    groups,base=get_train()
    docs=[];summed=base[500:].sum()
    for (b,edge),items in groups.items():
        x,y,index=np.concatenate(items,0).T
        e=x-y;train=index<500;check=~train
        original=e[check]@e[check]
        for step in STEPS[b]:
            codes=(np.rint(x).astype('i')//step)%(1<<b)
            d=phase(y,codes,b,step);design=basis(d,(1<<b)*step)
            coef=np.linalg.lstsq(design[train],e[train],rcond=1.e-6)[0]
            def measure(delta):
                er=x[check]-np.clip(y[check]+delta[check],0.,255.)
                return float(summed-original+er@er)
            result=dict(bits=b,texture=edge,step=step,coef=coef.tolist(),base=float(summed),center=measure(d),
                        model=measure(design@coef),samples=int(check.sum()))
            docs.append(result)
    best=min(docs,key=lambda x:(x['model'],x['texture'],x['bits'],x['step']))
    b,step=best['bits'],best['step']
    x,y,index=np.concatenate(groups[b,best['texture']],0).T
    e=x-y
    codes=(np.rint(x).astype('i')//step)%(1<<b)
    design=basis(phase(y,codes,b,step),(1<<b)*step)
    coef=np.linalg.lstsq(design,e,rcond=1.e-6)[0]
    profile=dict(bits=b,texture=best['texture'],step=step,coef=coef.tolist())
    folder=FOLDER/'fold_fit';folder.mkdir(exist_ok=True)
    (folder/'fit.json').write_text(json.dumps(dict(rows=docs,fit=500,valid=163,final=663,selection=docs.index(best),profile=profile),indent=1,allow_nan=False))
    print('chosen',profile,'holdout gain',10*np.log10(best['base']/best['model']),'naive',10*np.log10(best['base']/best['center']),flush=True)
    for i in STEPS:
        t=min((d for d in docs if d['bits']==i),key=lambda q:q['model'])
        print(i,t['step'],t['texture'],10*np.log10(t['base']/t['model']),flush=True)
if __name__=='__main__':train()
