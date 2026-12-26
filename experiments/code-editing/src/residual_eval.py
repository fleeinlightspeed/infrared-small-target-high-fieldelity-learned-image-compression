"""Read committed streams and the frozen postfilter. No model or file selection."""
import base64
from residual_data import *
from residual_net import load_filter
from detect_eval import Secondary
from dna_detect import Independent
from score import Labels
from review import bounds,as_b64

def torch_y(a):
    return torch.as_tensor(a,dtype=torch.float32,device=DEVICE)[None,None]

def views(model,mode,name):
    stem=name[:-4]
    base=(HERE/'runs/originalA/packets'/(stem+'.bin')).read_bytes()
    if mode=='ordinary':
        y,maps,source=read_cached('test',name)
        Y=torch_y(y)
        view={'A':(Y,sha(base),len(base)),'Blind':(model(Y),sha(base),len(base))}
        for kind,item in [(1,'One'),(3,'Three')]:
            extra,ids=map(torch_y,maps[kind])
            info=source[str(kind)]
            view[item]=((Y+extra).clamp(0.,255.),info['sha'],info['bytes'])
        view['Guided']=(model(Y,extra,ids),info['sha'],info['bytes'])
    else:
        source=json.loads((ROOT/'matched'/(stem+'.json')).read_text())
        assert source['name']==name and source['reference']==sha(base)
        array=np.load(CACHED/'matched'/(stem+'.npy'),allow_pickle=False)
        assert sha(array.tobytes())==source['recon']
        Y=torch_y(array)
        packet=(ROOT/'matched'/(stem+'_3.bin')).read_bytes()
        raw,d,m=unwrap(packet)
        assert sha(packet)==source['sha']and sha(raw)==source['base']
        extra,ids=map(torch_y,(d,m))
        view={'Slim':(Y,sha(raw),len(raw)),'Aligned':((Y+extra).clamp(0.,255.),sha(packet),len(packet)),
              'AlignedNet':(model(Y,extra,ids),sha(packet),len(packet))}
    return view

def analyze_view(pred,detectors,frame_sha,size,gt,reference,cuts):
    arr=pred[0,0].cpu().numpy()
    assert np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=255.001
    assert arr.dtype==np.float32 and arr.shape==(256,256)
    sse=(arr.astype('f8')-reference.astype('f8'))**2
    masks={tag:np.flatnonzero(det.predicted(pred)).tolist()for tag,det in detectors.items()}
    return dict(sha=frame_sha,bytes=size,pixels=sha(arr.tobytes()),target_px=int(gt.sum()),
        target_sse=float(sse[gt].sum()),bg_sse=float(sse[~gt].sum()),target=as_b64(arr[gt],'<f4'),
        cuts=[as_b64(arr[y,x],'<f4')for y,x,j in cuts],pred=masks)

@torch.no_grad()
def assess(mode,start,n):
    if DEVICE=='cuda':memory_bound()
    assert torch.are_deterministic_algorithms_enabled()
    assert mode in ('ordinary','matched')
    frozen=ROOT/'filter/epoch_100.pt'
    stamp=sha(frozen.read_bytes())
    assert stamp==json.loads((ROOT/'filter/model.json').read_text())['sha']
    net=load_filter(frozen,DEVICE)
    detectors={'msh':Secondary(),'dna':Independent()}
    seq=sequence('test')
    assert 0<=start<start+n<=len(seq)
    directory=HERE/'tables/residual664'/mode
    directory.mkdir(parents=True,exist_ok=True)
    ref=Images();labels=Labels()
    t0=now()
    for index,name in enumerate(seq[start:start+n],start):
        file=directory/(name[:-4]+'.json')
        if file.exists():
            saved=json.loads(file.read_text())
            assert saved['name']==name and saved['model']==stamp
            continue
        # All displayed outputs and their bytes are fixed before labels are accessed.
        output=views(net,mode,name)
        x,core,b=ref.read([name])
        u=luma(x)[0,0].cpu().numpy()
        gt=labels.get(name)
        cuts=bounds(gt)
        sites=np.zeros_like(gt)
        tag='test'if mode=='ordinary'else 'matched'
        for k in ([1,3]if mode=='ordinary'else [3]):
            buf=(ROOT/tag/(name[:-4]+f'_{k}.bin')).read_bytes()
            _,_,m=unwrap(buf);sites|=m.astype(bool)
        y=next(iter(output.values()))[0][0,0].cpu().numpy()
        saved=dict(name=name,mode=mode,model=stamp,gt=np.flatnonzero(gt).tolist(),ref=as_b64(u[gt],'<f4'),
              tiles=[dict(top=v.start,left=h.start,id=j)for v,h,j in cuts],
              points=np.flatnonzero(sites).tolist(),original=as_b64(u[sites],'<f4'),before=as_b64(y[sites],'<f4'),
              outputs={k:analyze_view(a,detectors,hs,z,gt,u,cuts)for k,(a,hs,z)in output.items()})
        save_text(file,saved)
        if (index+1)%16==0 or index==start or index+1==start+n:
            print('assessed',mode,index+1,'streams',len(output),'elapsed',round(now()-t0,2),flush=True)
    print('complete assessment',mode,start,n,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['ordinary','matched']);p.add_argument('--start',type=int,default=0)
    p.add_argument('--n',type=int,default=664)
    assess(**vars(p.parse_args()))
