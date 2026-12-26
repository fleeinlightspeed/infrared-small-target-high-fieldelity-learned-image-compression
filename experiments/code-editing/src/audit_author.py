"""Trace the estimated versus arithmetic-coded rates for uncentred z."""
from author import ScaleHyperpriorSGA, met
from pack_author import *
from score import rows_csv
@torch.no_grad()
def split_rates(name,steps):
    root=HERE/'runs/Author'; stem=Path(name).stem+'_'+str(steps)
    rec=json.loads((root/(stem+'.json')).read_text())
    arrays=np.load(root/(stem+'.npz'),allow_pickle=False)
    cd=XuCoder(Model('B'))
    net=ScaleHyperpriorSGA(128,192)
    w=torch_data(HERE/'cache/bmshj2018-hyperprior-1-7eb97409.pth.tar','7eb97409f2dcdd46afdd3cab13d288b76aa787dc74cfc4794988aa7504bb71fe')
    net.load_state_dict(load_state_dict(w))
    net=net.eval().requires_grad_(False).to(DEVICE)
    x=Images().read([name])[0] if (HERE/'inputs/raw.zip').exists() and name!='kodim01.png' else None
    if x is None:
        with Image.open(HERE/'cache'/name)as im:
            x=torch.from_numpy(np.array(im.convert('RGB'))).to(DEVICE).float().permute(2,0,1).unsqueeze(0).contiguous()/255.
    npix=x.shape[-2]*x.shape[-1]
    result=[]
    for phase,k in [('init','0'),('edited','')]:
        y,z=[torch.from_numpy(arrays[v+k]).to(DEVICE)for v in ['y','z']]
        src=net(x,'round',y,z)
        bpp,mse,cost=met(x,src)
        orig=rec['init'] if k else rec['trajectory'][-1]
        assert abs(bpp.item()-orig['bpp_likelihood'])<1e-6
        assert abs(mse.item()-orig['mse'])<.001
        by,bz=[-src['likelihoods'][a].log2().sum().item() for a in ['y','z']]
        zhard=net.entropy_bottleneck(z.round())
        zbits=-zhard.log2().sum().item()
        diff=(-zhard.log2()+src['likelihoods']['z'].log2())
        zwire=cd.zencode(z.round(),0)
        zhat,_=cd.zdecode(zwire,0,z.shape[-2:])
        assert zhat.equal(z.round())
        ix=cd.net.gaussian_conditional.build_indexes(cd.net.h_s(zhat))
        ywire=cd.net.gaussian_conditional.compress(y.round(),ix)[0]
        yhat=cd.net.gaussian_conditional.decompress([ywire],ix)
        assert yhat.equal(y.round())
        rgb=cd.net.g_s(yhat)
        assert (rgb-src['x_hat']).abs().max()<1e-6
        frame=b'BXA1'+wire.frame_pack(x.shape[-2:],z.shape[-2:],b'',zwire,ywire)[4:]
        pkt=root/(stem+'_'+phase+'.bin')
        if pkt.exists():assert pkt.read_bytes()==frame
        else:pkt.write_bytes(frame)
        row=dict(name=name,phase=phase,orig_estimate=bpp.item(),est_y_bits=by,est_z_bits=bz,hard_est_z_bits=zbits,hard_est_bpp=(by+zbits)/npix,spikes_gt_10_bits=int((diff>10.).sum()),z_symbols=z.numel(),z_abs_gt_half=int((z.abs()>=.5).sum()),header_bytes=28,y_bytes=len(ywire),z_bytes=len(zwire),bytes=len(frame),actual_bpp=8*len(frame)/npix,rgb_psnr=10*math.log10(65025/mse.item()),packet_sha256=sha(frame))
        result.append(row)
        print({a:round(b,6) if isinstance(b,float)else b for a,b in row.items()})
    rows_csv(root/(stem+'_audit.csv'),result)
if __name__=='__main__':split_rates(sys.argv[1],int(sys.argv[2]))
