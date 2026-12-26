"""A on the current device. Frozen original FTIC, no ROI conditioning or code edits."""
from perception import network
from model_id import id_of
from score import *
import tempfile

SOURCE='03981a4e88b829087c6ca863c0191c21916bc9fc4295d2452010405aa7e58e3e'
MODEL='ca9ead608f6f2484cd2fe9c963d515daee0f3162188534e21f68798ec8328538'
INFERENCE='3ba9235aa56c73fa9dc0b4a8f19ca77620092879a495d4b53c7db86e776749c0'

def index_sha(q):
    # Range coding transmits integer values. torch.round can also produce IEEE -0.0.
    assert q.equal(q.int().float())
    return sha(q.int().cpu().numpy().tobytes())

@torch.no_grad()
def study(limit,tag):
    if os.getenv('CE_A_CKPT'):
        ck=torch_data(Path(os.environ['CE_A_CKPT']),SOURCE)
        assert ck['config']['group']=='A'
    else:
        f=HERE/'cache/A.pt'
        if not f.exists():f=HERE.parent/'night-study/weights/A.pt'
        ck=torch_data(f,INFERENCE)
        assert ck['group']=='A'
    assert ck['epoch']==100 and id_of(ck['model'])==MODEL
    net=FrequencyAwareTransFormer()
    net.load_state_dict(ck['model'],strict=True)
    del ck
    net.eval().requires_grad_(False).to(DEVICE)
    net.entropy_bottleneck.update(force=True)
    output=HERE/'runs'/tag
    paths=output/'packets';paths.mkdir(parents=True,exist_ok=True)
    names=(HERE/'inputs/test.txt').read_text().splitlines()[:limit]
    assert len(names)==limit and len(names)==len(set(names))
    data=Images()
    history=[]
    print('A',DEVICE,torch.__version__,MODEL,torch.are_deterministic_algorithms_enabled(),flush=True)
    with tempfile.TemporaryDirectory()as tmp:
        scratch=Path(tmp)/'entropy'
        for i,n in enumerate(names):
            x,_,_=data.read([n])
            code,q,stats=wire.encode(net,x,(256,256),'skip_local',scratch)
            packet=paths/(n[:-4]+'.bin')
            if packet.exists():assert packet.read_bytes()==code
            else:packet.write_bytes(code)
            history.append(dict(name=n,stream=packet.name,size=len(code),sha=sha(code),
                                seconds=stats['enc_ms']/1000,integer_sha=index_sha(q)))
            if (i+1)%32==0:print('encoded',i+1,'/',len(names),flush=True)
        save_text(output/'manifest.json',dict(arch='A',sha=MODEL,split='test',device=DEVICE,
             deterministic=torch.are_deterministic_algorithms_enabled(),images=history))
        d=network();gt=Labels();rows=[];objects=[];dist=[]
        for i,r in enumerate(history):
            n=r['name']
            x,c,_=data.read([n])
            b=(paths/r['stream']).read_bytes()
            assert sha(b)==r['sha']
            q,im,_ = wire.decode(net,b,'skip_local',scratch)
            assert index_sha(q)==r['integer_sha']
            row,objs=metrics(x,c,im,gt.get(n))
            rows.append(dict(tag=tag,arch='A',name=n,kind='base',step=0,bytes=len(b),dy=1.,dz=1.,
                             seconds=r['seconds'],delta_bytes=0,baseline=1,sha=r['sha'],**row))
            objects.extend(dict(tag=tag,name=n,kind='base',**a)for a in objs)
            dist.append(dict(name=n,kind='base',sha=r['sha'],dists=float(d(x,im))))
            if (i+1)%32==0:print('decoded',i+1,'/',len(names),flush=True)
        for key,value in [('results',rows),('objects',objects),('dists',dist)]:rows_csv(output/(key+'.csv'),value)
    print('verified',len(names),len(objects),'objects',sum(r['bytes']for r in rows),'bytes',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,default=664)
    p.add_argument('--tag',default='originalA')
    a=p.parse_args()
    study(a.limit,a.tag)
