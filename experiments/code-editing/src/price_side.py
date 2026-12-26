"""An optional dead-zone calibration on training inputs for a fixed target trailer budget."""
from residual_data import *
from scipy.ndimage import label as components
WIDTHS=(0.,.001,.002,.004,.006,.008,.012,.016,.024,.032,.048)
def round_outside(y,c,width):
    support=F.max_pool2d(F.max_pool2d(c,16),3,1,1).bool()
    clear=(y.abs()<.5+width)&~support
    q=y.round().masked_fill(clear,0.)
    return q

@torch.no_grad()
def calibrate(n=96):
    if DEVICE=='cuda':memory_bound()
    assert torch.are_deterministic_algorithms_enabled()
    db=Train();m=Model('A');cd=Coder(m)
    rows=[];p=ROOT/'calibration';p.mkdir(parents=True,exist_ok=True)
    for i,name in enumerate(sequence('train')[:n]):
        x,c,b=db.read([name])
        y,z=m.enc(x,b);r=z.round()
        total=components(c[0,0].cpu().numpy().astype(bool),np.ones((3,3),np.uint8))[1]
        sizes=[];changed=[];hashes=[]
        for width in WIDTHS:
            q=round_outside(y,c,width)
            raw=cd.encode(q,r)
            sizes.append(len(raw));changed.append(int((q!=y.round()).sum()))
            hashes.append(sha(raw))
            if width==0:
                assert q.equal(y.round())
                a=json.loads((ROOT/'train'/(name[:-4]+'.json')).read_text())
                if a['audited']:assert sha(raw)==a['reference']
        row=dict(name=name,extras=1+5*total,sizes=sizes,changed=changed,hashes=hashes)
        rows.append(row)
        if not (i+1)%16:print('calibration',i+1,'of',n,flush=True)
    sizes=[int(v)for v in np.array([a['sizes']for a in rows]).sum(0)]
    overhead=sum(r['extras']for r in rows)
    best=min(range(len(WIDTHS)),key=lambda k:(abs(sizes[k]+overhead-sizes[0]),k))
    result=dict(n=n,widths=list(WIDTHS),width=WIDTHS[best],extras=overhead,sizes=sizes,
                delta=int(sizes[best]+overhead-sizes[0]),rows=rows)
    save_text(p/'fit.json',result)
    print('calibrated',result['width'],sizes,'byte offset',result['delta'],flush=True)

@torch.no_grad()
def run_fixed(start,n):
    if DEVICE=='cuda':memory_bound()
    assert torch.are_deterministic_algorithms_enabled()
    proof=json.loads((ROOT/'calibration/fit.json').read_text())
    assert proof['n']==96 and tuple(proof['widths'])==WIDTHS
    w=proof['width'];assert w in WIDTHS
    m=Model('A');cd=Coder(m);db=Images()
    folder=ROOT/'matched';cache=CACHED/'matched'
    for d in (folder,cache):d.mkdir(parents=True,exist_ok=True)
    order=sequence('test')
    assert 0<=start<start+n<=len(order)
    tick=now()
    for j,name in enumerate(order[start:start+n],start):
        stem=name[:-4];file=folder/(stem+'.json')
        if file.exists():
            assert json.loads(file.read_text())['width']==w
            continue
        x,c,b=db.read([name])
        y,z=m.enc(x,b)
        q=round_outside(y,c,w);r=z.round()
        delta=(q-y.round()).abs()
        assert delta.max()<=1
        never=F.max_pool2d(F.max_pool2d(c,16),3,1,1)
        assert (delta*never).count_nonzero()==0
        out=luma(synth(m,q,r))
        error=(luma(x)-out)[0,0].cpu().numpy()
        side=pack_side(error,c[0,0].cpu().numpy().astype(bool),3)
        raw,recon=cd.checked(q,r)
        gray=luma(recon)[0,0].cpu().numpy()
        diff=float(np.abs(gray-out[0,0].cpu().numpy()).max())
        assert diff<.051
        original=(HERE/'runs/originalA/packets'/(stem+'.bin')).read_bytes()
        if not delta.count_nonzero():assert original==raw
        blob=wrap(raw,side,3)
        file_packet=folder/(stem+'_3.bin')
        file_packet.write_bytes(blob)
        recovered,d,mark=unwrap(file_packet.read_bytes())
        assert recovered==raw and np.all(c[0,0].cpu().numpy()[mark.astype(bool)]==1.)
        store_image(cache/(stem+'.npy'),gray)
        save_text(file,dict(name=name,width=w,base=sha(raw),base_bytes=len(raw),sha=sha(blob),bytes=len(blob),edits=int(delta.sum()),
                        reference=sha(original),recon=sha(gray.tobytes()),fast_delta=diff,**packinfo(side,gray.shape,3)))
        if (j+1)%16==0 or j==start or j+1==start+n:print('fixed width',w,j+1,'avg',round((now()-tick)/(j+1-start),3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--calibrate',action='store_true')
    p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,default=664)
    a=p.parse_args()
    if a.calibrate:calibrate()
    else:run_fixed(a.start,a.n)
