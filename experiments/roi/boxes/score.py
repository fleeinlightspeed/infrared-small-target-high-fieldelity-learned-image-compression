"""Reads labels only after the predicted bitstream has been emitted."""
from pathlib import Path
import numpy as np,json,zipfile,csv,hashlib,struct,sys
from scipy.ndimage import label
from PIL import Image
B=Path('boxes')
hdr=struct.Struct('>3sBHHHI')
def load(path):return np.array(Image.open(path).convert('L'))
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
def write(name,rows):
    with (B/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def compare(a,b):
    return int(((a>0)&(b>0)).sum())
def cc(a):return label(a,np.ones((3,3)))
def hits(labels,binary):return len(np.unique(labels[(labels>0)&binary]))
def detstats():
    records=[]
    for r in json.loads((B/'inputs.json').read_text()):
        d,i=r['set'],r['i']
        p=B/'maps'/d/str(i)
        gt=load(Path('server96')/r['path'].replace('/image/','/mask/'))>0
        pred=load(p/'prediction.png')>0
        mask=load(p/'region.png')>0
        gid,gn=cc(gt)
        pid,pn=cc(pred)
        assert np.array_equal(load(p/'quality.png'),45+50*mask)
        records.append(dict(ds=d,i=i,bench=int(r['score']),gt_objects=gn,components=pn,
                            raw_hits=hits(gid,pred),box_hits=hits(gid,mask),unmatched=pn-hits(pid,gt),
                            pixels=mask.size,gt_px=gt.sum(),pred_px=pred.sum(),box_px=mask.sum(),
                            raw_tp=compare(gt,pred),box_tp=compare(gt,mask)))
    write('detection.csv',records)
    for d in ('NUDT','IR','SIRST'):
        for subset in [True,False]:
            a=[r for r in records if r['ds']==d and (not subset or r['bench'])]
            def s(k):return sum(r[k] for r in a)
            print(d,len(a),'raw/box/count',s('raw_hits'),s('box_hits'),s('gt_objects'),'missed pixels',s('gt_px')-s('box_tp'),'px recall',s('box_tp')/s('gt_px'),'coverage',s('box_px')/s('pixels'),'unmatched',s('unmatched'))
    return records
def aggregate(modes):
    res=[]; detail=[]
    prev={}
    for name in ('main','irtest','sirsttest','uniform'):
        for r in read(Path(name)/'song.csv'):
            if r['mode'] not in ('full','roi','match'):continue
            m={'full':'q0.45','roi':'gt7','match':'q0.475'}[r['mode']]
            d,i=r['dataset'],int(r['index'])
            prev[d,i,m]=[float(r[k]) for k in ('n','t','total','sse','tse')]
    inputs={(row['set'],row['i']):row for row in json.loads((B/'inputs.json').read_text()) if row['score']}
    for mode in modes:
        base=B/mode
        rows=read(base/'packets.csv')
        with zipfile.ZipFile(base/'packets.zip') as z:
            assert len(rows)==len(z.namelist())==(48 if mode in ('pred','rot') else 32)
            for r in rows:
                d,i=r['ds'],int(r['i'])
                x=inputs[d,i]
                b=z.read(f'{d}/{i}.bin')
                assert hashlib.sha256(b).hexdigest()==r['sha256']
                magic,key,h,w,q,nz=hdr.unpack_from(b)
                assert (magic,key,q,nz)==(b'RC1',0,0,int(r['z']))
                assert len(b)==int(r['total'])==hdr.size+int(r['y'])+nz
                gt=load(Path('server96')/x['path'].replace('/image/','/mask/'))>0
                src=load(Path('server96')/x['path'])
                rec=load(base/d/f'{i}.png')
                assert rec.shape==src.shape==gt.shape==(h,w)
                assert hashlib.sha256(rec.tobytes()).hexdigest()==r['recon_sha256']
                err=(rec.astype(float)-src)**2
                v=[gt.size,gt.sum(),len(b),err.sum(),err[gt].sum()]
                assert v[:2]==prev[d,i,'q0.45'][:2]
                prev[d,i,mode]=v
    for d in ('NUDT','IR','SIRST'):
        ids=[i for ds,i in inputs if ds==d]
        def vals(k):return np.array([prev[d,i,k] for i in ids]).T
        a=vals('pred')
        draw=np.random.default_rng(202603).integers(len(ids),size=(5000,len(ids)))
        for m in ['q0.45','q0.475','q0.4671','pred','gt','rot','gt7']:
            if (d,ids[0],m) not in prev:continue
            v=vals(m)
            n,t,b,s,e=v.sum(1)
            def p(n,s):return 10*np.log10(65025*n/s)
            ci=np.percentile(10*np.log10(v[4][draw].sum(1)/a[4][draw].sum(1)),[2.5,97.5])
            row=dict(dataset=d,mode=m,images=len(ids),bytes=int(b),bpp=8*b/n,target=p(t,e),background=p(n-t,s-e),full=p(n,s),target_mse=e/t,
                     pred_rate_pct=(a[2].sum()/b-1)*100,pred_target_delta=10*np.log10(e/a[4].sum()),
                     pred_mse_pct=100*(a[4].sum()/e-1),lo=ci[0],hi=ci[1],pred_wins=int((v[4]>a[4]).sum()))
            print('{dataset} {mode} {bpp:.6f} {target:.4f} {background:.3f} {full:.3f} diff {pred_target_delta:.3f} CI {lo:.2f} {hi:.2f} wins {pred_wins}'.format(**row))
            res.append(row)
            for i,(n,t,b,s,e) in zip(ids,v.T):
                detail.append(dict(dataset=d,i=i,mode=m,bytes=int(b),bpp=8*b/n,pixels=int(n),target_px=int(t),
                                   sse=int(s),target_sse=int(e),target_mse=e/t))
    write('results.csv',res);write('per_image.csv',detail)
if __name__=='__main__':
    detstats()
    if len(sys.argv)>1:aggregate(sys.argv[1:])
