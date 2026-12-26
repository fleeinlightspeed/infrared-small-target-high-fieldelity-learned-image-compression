import argparse,random,csv,json,zipfile,time,hashlib
from pathlib import Path
import numpy as np
from data import pixels
from codec import *
data=json.loads(Path('data.json').read_text())
def plan(k,mask):
    fg=F.max_pool2d(mask,15,1,7)
    if k=='song':
        # full(0.45), then elevate only the selected area to 0.95.
        return [('full',0.,mask*0+.45),('roi',0.,.45+.5*fg),('high',0.,mask*0+.95)]
    if k=='kao':
        # prompt-controlled global lambda=0.013, plus an additional lower full rate
        q=math.log(.013/.0018)/math.log(.0932/.0018)
        return [('full',q,mask*0+1),('roi',q,.2+.8*fg),('low',.25,mask*0+1)]
    return [('full',0.,mask*0+1),('roi',0.,fg),('low',0.,mask*0)]
def selection(n):
    for d in __import__("os").environ.get("BENCH_SETS","NUDT,IR,SIRST").split(","):
        for idx in random.Random(202603).sample(range(len(data[d])),min(n,len(data[d]))):
            yield d,idx,data[d][idx]
def main():
    a=argparse.ArgumentParser()
    a.add_argument('k',choices=KEYS)
    a.add_argument('--n',type=int,default=32)
    a.add_argument('--dir',default='trial')
    args=a.parse_args()
    k=args.k
    out=Path(args.dir)
    out.mkdir(exist_ok=True)
    m=load(k)
    device=next(m.buffers()).device
    start=time.time()
    with zipfile.ZipFile(out/(k+'.zip'),'w') as arc,open(out/(k+'.csv'),'w') as f:
        writer=None
        for i,(ds,idx,r) in enumerate(selection(args.n)):
            im=pixels(r['src'],'L')
            assert hashlib.sha256(im.tobytes()).hexdigest()==r['sha']
            gt=pixels(r['mask'],'L')>0
            x=torch.from_numpy(pixels(r['src'])).to(device).permute(2,0,1)[None]/255
            mask=torch.tensor(gt,device=device,dtype=x.dtype)[None,None]
            for name,rate,roi in plan(k,mask):
                b,expected=encode(m,k,x,roi,rate)
                arc.writestr(f'{ds}/{idx}/{name}.bin',b)
                rec,latent=decode(m,k,b)
                if expected is not None:assert torch.equal(expected,latent)
                assert rec.shape==x.shape and rec.isfinite().all()
                if i==0 or idx==0:
                    if k=='song':ref=m(x,roi)
                    if k=='jin':ref=m(x,F.max_pool2d(roi,2))
                    if k=='kao':
                        q=roi*0+round(rate*10000)/10000
                        ref=m(x,q,q[:,:,::16,::16],roi)
                    torch.testing.assert_close(ref['x_hat'].clamp(0,1),rec,rtol=1e-5,atol=1e-5)
                pic=(rec[0].permute(1,2,0)@rec.new_tensor([.299,.587,.114])*255).round().byte().cpu().numpy()
                err=(pic.astype(float)-im)**2
                zb=HDR.unpack_from(b)[-1]
                row=dict(model=k,dataset=ds,index=idx,mode=name,n=gt.size,t=int(gt.sum()),
                         header=HDR.size,z=zb,y=len(b)-HDR.size-zb,total=len(b),sse=err.sum(),tse=err[gt].sum(),
                         digest=hashlib.sha256(pic.tobytes()).hexdigest())
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            if i%8==0:print(k,ds,i,time.time()-start)
    print('finished',i+1, time.time()-start)
if __name__=='__main__':
    with torch.no_grad():main()
