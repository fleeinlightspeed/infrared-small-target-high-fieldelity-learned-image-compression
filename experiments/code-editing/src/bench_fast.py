"""Measure one image from decoded input bytes to packet and back, including the detector."""
from fast_codec import *
from codec_env import current
from direct_a import memory_bound
from fit import save_text
from fast import image
from score import rows_csv
import argparse,subprocess

def processes():
    if DEVICE=='cpu':return []
    s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    return [list(map(int,x.split(',')))for x in s.splitlines()if x.strip()]

def compare(name,route,blob,gray,core):
    f=name[:-4]
    folder=HERE/'runs'
    tested=folder/'extraA'
    decoded=None
    if route in ('A','Blind'):
        target=(folder/'originalA/packets'/(f+'.bin')).read_bytes()
    elif route in ('Feed','Sharp','Unit'):
        target=(folder/('Aone_'+route)/'packets'/(f+'_z+0_s1.bin')).read_bytes()
    elif route in BLOCK or route in FOLD:
        where=('fold_' if route in FOLD else 'block_')+('matched' if route in ADJUST else 'test')
        target=(tested/where/(f+'.bin')).read_bytes()
    elif route=='Slim':
        target=unwrap((tested/'matched'/(f+'_3.bin')).read_bytes())[0]
    else:
        sub='test' if route not in ADJUST else 'matched'
        target=(tested/sub/(f+'_'+str(EXTRA[route])+'.bin')).read_bytes()
    if route not in ('Feed','Sharp','Unit'):
        mode='matched' if route in ADJUST else 'ordinary'
        path=HERE/'tables/residual664'/mode/(f+'.json')
        if route in BLOCK or route in FOLD:
            kind='fold_' if route in FOLD else 'block_'
            path=HERE/'tables/residual664'/(kind+mode)/(f+'.json')
            decoded=json.loads(path.read_text())['output']['pixels']
        elif path.is_file():decoded=json.loads(path.read_text())['outputs'][route]['pixels']
    assert blob==target,(name,route,sha(blob),sha(target))
    if decoded:assert decoded==sha(gray.tobytes()),(name,route,decoded,sha(gray.tobytes()))
    return decoded is not None

def bench(n=32,repeat=1,tag='fast',detector=DEVICE,allow_busy=False):
    if DEVICE=='cuda':memory_bound()
    names=(HERE/'inputs/test.txt').read_text().splitlines()
    assert 1<=n<len(names) and repeat>=1 and tag.isalnum()
    cases=names[n:n+1]+names[:n]*repeat
    routes=list(ROUTES)
    db=zipfile.ZipFile(HERE/'inputs/raw.zip')
    hints=json.loads(zlib.decompress((HERE/'inputs/prediction.z').read_bytes()))
    m=Fast(routes,detector=detector)
    env=dict(environment=current(),detector=detector,allow_busy=allow_busy,n=n,repeat=repeat,warmup=cases[0],routes=routes,load=[])
    entries=[]
    for j,name in enumerate(cases):
        with Image.open(io.BytesIO(db.read(name)))as im:a=np.array(im.convert('RGB'))
        procs=processes()
        if not allow_busy and DEVICE=='cuda':assert len(procs)==1,procs
        env['load'].append(procs)
        order=routes[j%len(routes):]+routes[:j%len(routes)]
        for route in order:
            if DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
            begin=now()
            x=to_model(a)
            c=m.mask(x)if route in PREDICT else None
            prediction=now()
            blob=m.send(x,c,route)
            sent=now()
            y=m.receive(blob,route in POST)
            end=now()
            peak=round(torch.cuda.max_memory_allocated()/2**20,2) if DEVICE=='cuda'else None
            if c is not None:assert np.flatnonzero(c[0,0].cpu().numpy()).tolist()==sorted(hints[name]),(name,route)
            exact=compare(name,route,blob,y,c)
            enc=1000*(sent-begin)
            if j:
                entries.append(dict(image=name,repeat=(j-1)//n+1,route=route,order=order.index(route),sha=sha(blob),bytes=len(blob),
                    pixels=sha(y.tobytes()),verified=int(exact),encode=enc,prepare=1000*(prediction-begin),pack=1000*(sent-prediction),
                    decode=1000*(end-sent),total=1000*(end-begin),gpu_peak_mib=peak))
        print(tag,j,name,'routes',len(routes),'complete',flush=True)
    out=HERE/'checks'
    rows_csv(out/(tag+'.csv'),entries)
    save_text(out/(tag+'.json'),env)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=32);p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--tag',default='fast');p.add_argument('--allow-busy',action='store_true')
    p.add_argument('--detector',choices=['cpu','cuda'],default=DEVICE)
    bench(**vars(p.parse_args()))
