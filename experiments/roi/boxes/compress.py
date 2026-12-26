"""From roi3 run python boxes/compress.py MODE. No access to GT for prediction modes."""
import sys,json,time,hashlib,zipfile,csv
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path.cwd()))
from codec import load,encode,decode,torch,HDR
bdir=Path('boxes')
inputs=json.loads((bdir/'inputs.json').read_text())
@torch.no_grad()
def run(m,mode):
    print('start',mode)
    start=time.time()
    out=bdir/mode
    out.mkdir(exist_ok=True)
    with open(out/'packets.csv','w') as f,zipfile.ZipFile(out/'packets.zip','w') as z:
        writer=csv.writer(f)
        writer.writerow(['ds','i','mode','header','y','z','total','sha256','recon_sha256'])
        for row in inputs:
            ds,i=row['set'],row['i']
            if not row['score'] or (mode not in ('pred','rot') and ds!='NUDT'):continue
            im=np.array(Image.open(Path('server96')/row['path']).convert('RGB'))
            x=torch.tensor(im).permute(2,0,1)[None]/255
            folder=bdir/'maps'/ds/str(i)
            if mode.startswith('q'):
                q=torch.full_like(x[:,:1],float(mode[1:]))
            else:
                name={'pred':'quality','gt':'gt_quality','rot':'rot_quality'}[mode]
                a=np.array(Image.open(folder/(name+'.png')))
                assert set(np.unique(a))<={45,95}
                q=torch.tensor(a)[None,None]/100
            b,_=encode(m,'song',x,q,0.)
            z.writestr(f'{ds}/{i}.bin',b)
            rec,_=decode(m,'song',b)
            assert rec.shape==x.shape and rec.isfinite().all()
            if i==86:
                torch.testing.assert_close(m(x,q)['x_hat'].clamp(0,1),rec,rtol=1e-5,atol=1e-5)
            pic=(rec[0].permute(1,2,0)@rec.new_tensor([.299,.587,.114])*255).round().byte().cpu().numpy()
            p=out/ds
            p.mkdir(exist_ok=True)
            Image.fromarray(pic).save(p/f'{i}.png')
            nz=HDR.unpack_from(b)[-1]
            writer.writerow([ds,i,mode,HDR.size,len(b)-nz-HDR.size,nz,len(b),hashlib.sha256(b).hexdigest(),hashlib.sha256(pic.tobytes()).hexdigest()])
            f.flush()
            print(mode,ds,i,len(b),round(time.time()-start,2))
    print('finished',mode)
if __name__=='__main__':
    net=load('song')
    for arg in sys.argv[1:]:run(net,arg)
