from pathlib import Path
import numpy as np
import csv,zipfile,struct,sys,json
from collections import defaultdict
data=json.loads(Path('data.json').read_text())
h=struct.Struct('>3sBHHHI')
def table(root,k):
    results=defaultdict(lambda:defaultdict(dict))
    rows=list(csv.DictReader(open(root/(k+'.csv'))))
    with zipfile.ZipFile(root/(k+'.zip')) as archive:
        assert len(archive.namelist())==len(rows)
        for r in rows:
            d,i,t=r['dataset'],int(r['index']),r['mode']
            n,tg,head,z,y,total=[int(r[key]) for key in ['n','t','header','z','y','total']]
            assert tg==data[d][i]['target']
            b=archive.read(f'{d}/{i}/{t}.bin')
            mark,model,H,W,rate,nz=h.unpack_from(b)
            assert (mark,model,H*W,nz)==(b'RC1',['song','kao','jin'].index(k),n,z)
            assert len(b)==total==head+z+y and head==h.size
            s,e=float(r['sse']),float(r['tse'])
            assert i not in results[d][t]
            results[d][t][i]=[n,tg,total,head,z,y,s,e]
    return results
def summary(k,d,modes):
    ids=sorted(modes['full'])
    ix=np.random.default_rng(420).integers(len(ids),size=(5000,len(ids)))
    assert all(sorted(m)==ids for m in modes.values())
    def vec(t):return np.array([modes[t][i] for i in ids]).T
    base=vec('full')
    for name in modes:
        cur=vec(name)
        n,t,b,header,z,y,s,e=cur.sum(1)
        def p(num,err):return 10*np.log10(65025*num/err)
        gain=10*np.log10(base[-1].sum()/e)
        lo,hi=np.percentile(10*np.log10(base[-1][ix].sum(1)/cur[-1][ix].sum(1)),[2.5,97.5])
        yield dict(model=k,dataset=d,mode=name,images=len(ids),target_pixels=int(t),bytes=int(b),
                   bpp=8*b/n,header_bpp=8*header/n,z_bpp=8*z/n,y_bpp=8*y/n,
                   rate_change_pct=(b/base[2].sum()-1)*100,target_psnr=p(t,e),target_mse=e/t,
                   bg_psnr=p(n-t,s-e),all_psnr=p(n,s),gain=gain,lo=lo,hi=hi,
                   wins=int((base[-1]>cur[-1]).sum()),ties=int((base[-1]==cur[-1]).sum()))
if __name__=='__main__':
    results=[]
    for a in sys.argv[1:]:
        root=Path(a)
        seen={}
        for k in ['song','kao','jin']:
            if not (root/(k+'.csv')).exists():continue
            ds=table(root,k)
            for d,modes in ds.items():
                assert seen.setdefault(d,set(modes['full']))==set(modes['full'])
                results.extend(summary(k,d,modes))
    with open('summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    for r in results:
        print('{model} {dataset} {mode:4} {images} {bpp:.5f} {rate_change_pct:+.2f}% tgt {target_psnr:.3f} bg {bg_psnr:.3f} all {all_psnr:.3f} d {gain:+.3f} [{lo:+.2f},{hi:+.2f}] {wins}'.format(**r))
