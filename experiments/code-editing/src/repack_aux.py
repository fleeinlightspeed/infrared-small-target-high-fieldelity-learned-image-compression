"""Project diagnostic for zero-mean Ballé only. Hold edited main symbols fixed."""
from pack_author import *
from score import rows_csv
import csv
@torch.no_grad()
def run_one(name,steps):
    stem=Path(name).stem+'_'+str(steps);p=HERE/'runs/Author'
    cd=XuCoder(Model('B'));net=cd.net
    with np.load(p/(stem+'.npz'),allow_pickle=False)as f:
        y,z,z0=[torch.from_numpy(f[k]).to(DEVICE)for k in ('y','z','z0')]
    h,w=[16*t for t in y.shape[-2:]]
    q=y.round()
    # With this backbone, decoding q uses entropy scales predicted from z,
    # and the reconstruction network then takes q as its sole input.
    target=net.g_s(q)
    with (p/(stem+'_audit.csv')).open(encoding='utf-8-sig')as f:
        original=list(csv.DictReader(f))[-1]
    variants={'edited':z.round(),'initial':z0.round(),
              'analysis_integer':net.h_a(q.abs()).round(),
              'analysis_float':net.h_a(y.abs()).round()}
    out=p/'aux';out.mkdir(exist_ok=True)
    rows=[]
    for method,r in variants.items():
        aux=cd.zencode(r,0)
        auxhat,_=cd.zdecode(aux,0,r.shape[-2:])
        assert r.equal(auxhat)
        ix=net.gaussian_conditional.build_indexes(net.h_s(auxhat))
        body=net.gaussian_conditional.compress(q,ix)[0]
        frame=b'BXA1'+wire.frame_pack((h,w),r.shape[-2:],b'',aux,body)[4:]
        filename=stem+'_'+method+'.bin'
        if method=='edited':
            assert sha(frame)==original['packet_sha256'] and frame==(p/filename).read_bytes()
        (out/filename).write_bytes(frame)
        # Read the stream back in full, including its hyperprior and dimension fields.
        hw,sh,header,zz,yy=wire.frame_unpack(b'FLX1'+(out/filename).read_bytes()[4:])
        assert tuple(hw)==(h,w) and not header and tuple(sh)==tuple(r.shape[-2:])
        rz,_=cd.zdecode(zz,0,sh)
        idx=net.gaussian_conditional.build_indexes(net.h_s(rz))
        restored=net.gaussian_conditional.decompress([yy],idx)
        assert q.equal(restored)
        image=net.g_s(restored)
        assert image.equal(target)
        rows.append(dict(image=name,variant=method,width=w,height=h,bytes=len(frame),z=len(zz),y=len(yy),
                         bpp=8*len(frame)/(w*h),changed_z=int((r!=variants['edited']).sum()),
                         rgb_psnr=float(original['rgb_psnr']),max_image_difference=float((image-target).abs().max()),
                         sha=sha(frame),file=filename))
    choice=min(rows,key=lambda r:r['bytes'])
    for r in rows:
        r['selected']=int(r is choice)
        print(name,r['variant'],r['bytes'],'bytes','z',r['z'],'y',r['y'],'max diff',r['max_image_difference'])
    rows_csv(out/(stem+'.csv'),rows)

if __name__=='__main__':run_one(sys.argv[1],int(sys.argv[2]))
