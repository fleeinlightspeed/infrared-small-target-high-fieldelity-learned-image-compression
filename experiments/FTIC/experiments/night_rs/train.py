from pathlib import Path
import sys, time, hashlib, os, json, math, fcntl
import torch
import numpy as np
from PIL import Image
from regions import Regions,DROP
from guard import TEACHER,STRENGTH,guard_loss,flipcode,components
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from models.flic import FrequencyAwareTransFormer
from utils.flic6_finetune_helpers import TargetWeightedRDLoss

DATA=Path('/data/dataset/NUDT_SIRST/1_1')
INIT=ROOT/'stage2_flic_comparison_lambda_0p0130_20261208/stage1/flic_lambda_0.013.pth.tar'
SEED=42
BATCH=8
LAMBDAS={'R':.01245,'S':.01245}
from focus import focus_loss, visibility

def images(split):
    files=sorted((DATA/split/'image').glob('*.png'))
    assert len(files)=={'train':663,'test':664}[split]
    return files

def get_image(p):
    with Image.open(p) as im:
        assert im.size==(256,256)
        return torch.from_numpy(np.array(im.convert('RGB'))).permute(2,0,1)

def get_gt(p):
    with Image.open(p.parents[1]/'mask'/p.name) as im:
        return torch.from_numpy(np.array(im.convert('L'))>0)[None]

def save(obj,p):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1<<22),b''): h.update(buf)
    return h.hexdigest()

def model(g):
    torch.manual_seed(SEED)
    base=FrequencyAwareTransFormer()
    state=torch.load(INIT,map_location='cpu',weights_only=True,mmap=True)['state_dict']
    base.load_state_dict(state,strict=True)
    if g!='A':
        from modulation import augment
        augment(base,'O' if g in LAMBDAS else g)
    return base.cuda()

def train(g,smoke=False):
    assert g in LAMBDAS
    folder=HERE/g
    folder.mkdir(exist_ok=True)
    lock=(folder/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    paths=images('train')
    assert not {p.name for p in paths}.intersection(p.name for p in images('test'))
    x=torch.stack([get_image(p) for p in paths]).cuda()
    gt=torch.stack([get_gt(p) for p in paths]).cuda()
    maps=Regions(paths,'train','O')
    alpha=4.
    weight=LAMBDAS[g]
    print('lambda',weight,'architecture O',flush=True)
    cache=torch.load(HERE/'teacher.pt',map_location='cpu',weights_only=True)
    assert cache['teacher']==TEACHER and cache['code']==sha(HERE/'guard.py')
    assert cache['names']==[p.name for p in paths]
    assert torch.equal(cache['idx'],components(gt.cpu()))
    weights=visibility(x,gt,cache['idx']).cuda()
    coords=cache['idx'].cuda()
    refs=cache['mse'].cuda()
    print('teacher',TEACHER,'strength',alpha,flush=True)
    net=model(g)
    rd=TargetWeightedRDLoss(lmbda_bg=weight,beta=1.,target_min_pixels=16,target_ratio_max=1024)
    params=dict(net.named_parameters())
    aux=[p for n,p in params.items() if n.endswith('.quantiles')]
    main=[p for n,p in params.items() if not n.endswith('.quantiles')]
    assert len(aux)==1
    opt=torch.optim.Adam(main,lr=1e-5,fused=True)
    qopt=torch.optim.Adam(aux,lr=1e-4)
    config=dict(group=g,seed=SEED,epochs=100,batch=BATCH,lr=1e-5,aux_lr=1e-4,lambda_bg=weight,
                init=sha(INIT),names=[p.name for p in paths],detector_map=sha(HERE/'train_maps.pt'),
                dropout=DROP,strength=alpha,teacher=TEACHER,reference=sha(HERE/'teacher.pt'),
                code={n:sha(HERE/n) for n in ['focus.py','modulation.py','sft.py','guard.py','teacher.py','regions.py','train.py','cores.z','pred.z']})
    start=0
    history=[]
    files=sorted(folder.glob('epoch_???.pt'))
    if files and not smoke:
        ck=torch.load(files[-1],map_location='cpu',weights_only=True,mmap=True)
        assert ck['config']==config
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        qopt.load_state_dict(ck['qopt'])
        start=ck['epoch']
        history=ck['history']
        del ck
    print('begin',g,len(paths),sum(p.numel() for p in net.parameters()),'resume',start,'GPU',os.getenv('CUDA_VISIBLE_DEVICES'),flush=True)
    for epoch in range(start+1,101):
        net.train()
        roi=maps.get(epoch)
        print('dropped',epoch,maps.dropped,flush=True)
        t=time.monotonic()
        torch.manual_seed(epoch+SEED*1000)
        rng=np.random.default_rng(epoch+SEED*1000)
        order=rng.permutation(len(paths))
        lr=1e-7+(1e-5-1e-7)*(1+math.cos(math.pi*(epoch-1)/100))/2
        opt.param_groups[0]['lr']=lr
        summary=torch.zeros(4,device='cuda',dtype=torch.float64)
        sums=torch.zeros(7,device='cuda',dtype=torch.float64)
        for j in range(0,len(paths),BATCH):
            ids=torch.as_tensor(order[j:j+BATCH],device='cuda')
            dims=[i for i in (2,3) if rng.integers(2)]
            def batch(z):
                a=z.index_select(0,ids)
                return a.flip(dims) if dims else a
            im=batch(x).float()/255
            mask=batch(gt)
            opt.zero_grad(set_to_none=True)
            qopt.zero_grad(set_to_none=True)
            region=batch(roi)
            out=net(im,region)
            loss,losses,stats=focus_loss(rd,out,im,mask,region,coords.index_select(0,ids),dims,
                                       refs[flipcode(dims)].index_select(0,ids),alpha,weights.index_select(0,ids),g)
            summary+=stats.double()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(main,1.,error_if_nonfinite=True)
            if smoke:
                w=[m.last.weight for m in net.sft.enc]
                assert len(w)==4 and all(p.grad is not None and p.grad.abs().sum()>0 for p in w)
            opt.step()
            qopt.zero_grad(set_to_none=True)
            aux_loss=net.aux_loss()
            aux_loss.backward()
            qopt.step()
            with torch.no_grad():
                error=(out['x_hat'].clamp(0,1)-im).square().mean(1,keepdim=True)
                sums+=torch.stack([loss*len(ids),losses['bpp_loss']*len(ids),(error*mask).sum(),
                    mask.sum(),(error*~mask).sum(),(~mask).sum(),norm*len(ids)]).double()
            if j==0 or (j//BATCH+1)%40==0:
                print(g,epoch,j+len(ids),'loss',float(loss.detach()),'peak_GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
            if smoke and j>=BATCH:
                print('guard statistics',summary.tolist())
                assert summary[2]>0 and summary[3]>0
                print('SMOKE OK',g)
                return
        l,r,st,nt,sb,nb,norm=sums.tolist()
        total,hits,active,added=summary.tolist()
        assert total==918 and 0<active<=918 and 0<hits<=903 and added>0
        record=dict(lambda_bg=weight,epoch=epoch,lr=lr,loss=l/len(paths),estimated_bpp=r/len(paths),
                    train_target=-10*math.log10(st/nt),train_bg=-10*math.log10(sb/nb),
                    strength=alpha,train_objects=int(total),covered=int(hits),penalized=int(active),guard_part=added/len(paths),
                    grad=norm/len(paths),seconds=time.monotonic()-t)
        history.append(record)
        print(g,json.dumps(record,allow_nan=False),flush=True)
        if epoch in (50,100):
            p=folder/f'epoch_{epoch:03}.pt'
            save(dict(model=net.state_dict(),opt=opt.state_dict(),qopt=qopt.state_dict(),config=config,
                      epoch=epoch,history=history),p)
            check=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
            assert check['epoch']==epoch and check['config']==config
            del check
            p.with_suffix('.sha256').write_text(sha(p)+'  '+p.name+'\n')
            print('saved',p,flush=True)
    assert len(list(folder.glob('epoch_???.pt')))==2
    print('COMPLETE',g)

if __name__=='__main__':
    train(sys.argv[1],'--smoke' in sys.argv)
