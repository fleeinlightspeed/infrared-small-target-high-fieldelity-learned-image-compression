"""A single supervised decoder for the ordinary and sparsely corrected streams."""
from residual_net import Filter,load_filter
from residual_data import ROOT,Train,sequence,read_cached
from base import HERE,DEVICE,sha,now,luma
from direct_a import memory_bound
from fit import save_text
import torch,math,numpy as np,argparse
SEED=20261226
def read_samples(n):
    db=Train()
    items=[];spots=[];index=[]
    for name in sequence('train')[:n]:
        y,results,meta=read_cached('train',name)
        d,m=results[3]
        with db.zip.open(name)as f:
            from PIL import Image
            with Image.open(f)as image:
                raw=np.asarray(image.convert('RGB')).copy()
        img=torch.from_numpy(raw).permute(2,0,1)[None].float().div_(255.)
        ref=luma(img)[0,0]
        region=np.zeros((256,256),np.float32)
        region.flat[db.cores[name]]=1
        assert not np.any((m>0)&(region==0))
        spots.append(np.argwhere(region))
        items.append(torch.stack([torch.from_numpy(y),torch.from_numpy(d),torch.from_numpy(m).float(),ref,torch.from_numpy(region)]))
        index.append(dict(name=name,reconstruction=meta['recon'],profile=meta['3']['sha'],pred=meta['pred']))
    print('training inputs',len(items),'prepared',flush=True)
    return items,spots,index

def mini(items,spots,which,random):
    batch=[]
    for i in which:
        loc=spots[i]
        if len(loc) and random.random()<.75:
            center=loc[random.integers(len(loc))]
            top=np.clip(center-32+random.integers(-10,11,(2,)),0,192)//2*2
        else:top=random.integers(0,97,(2,))*2
        v,u=top
        batch.append(items[i][:,v:v+64,u:u+64])
    y,d,m,target,zone=torch.stack(batch).to(DEVICE).split(1,1)
    none=torch.zeros_like(d)
    return [torch.cat(t) for t in ((y,y),(none,d),(none,m),(target,target),(zone,zone))]
def loss_map(out,target,zone):
    e=(out-target).square()[:,:,8:-8,8:-8]
    c=zone[:,:,8:-8,8:-8]
    w=1.+32.*c
    loss=(e*w).sum()/w.sum()
    x=torch.stack((e.sum(),(e*c).sum(),c.sum(),e.new_tensor(float(e.numel()))))
    return loss,x
def train(smoke=False):
    if DEVICE=='cuda':memory_bound()
    assert torch.are_deterministic_algorithms_enabled()
    torch.manual_seed(SEED)
    net=Filter().to(DEVICE)
    n=2 if smoke else 663
    items,spots,index=read_samples(n)
    out=ROOT/('trial'if smoke else 'filter')
    out.mkdir(parents=True,exist_ok=True)
    save_text(out/'inputs.json',index)
    params=sum(p.numel()for p in net.parameters())
    settings=dict(seed=SEED,train=n,parameters=params,rate=1e-3,epochs=100,crop=64,margin=8,patches=16,core=32,core_crop=.75)
    save_text(out/'settings.json',settings)
    print(settings,flush=True)
    optimizer=torch.optim.Adam(net.parameters(),lr=1e-3,foreach=False)
    start=0;stats=[];resume=out/'resume.pt'
    if resume.exists()and not smoke:
        prev=torch.load(resume,map_location='cpu',weights_only=True)
        assert prev['settings']==settings
        start=prev['epoch'];stats=prev['stats']
        net.load_state_dict(prev['model'],strict=True)
        optimizer.load_state_dict(prev['optimizer'])
    def checkpoint(state,path):
        tmp=path.with_suffix('.part')
        torch.save(state,tmp)
        tmp.replace(path)
    limit=3 if smoke else 100
    for epoch in range(start+1,limit+1):
        tick=now()
        net.train()
        rng=np.random.default_rng(SEED+epoch)
        order=rng.permutation(n)
        lr=1e-5+.5*(1e-3-1e-5)*(1+math.cos(math.pi*(epoch-1)/99))
        optimizer.param_groups[0]['lr']=lr
        accum=torch.zeros((2,4),device=DEVICE,dtype=torch.float64)
        for j in range(0,n,16):
            y,d,m,target,zone=mini(items,spots,order[j:j+16],rng)
            optimizer.zero_grad(set_to_none=True)
            pred=net(y,d,m)
            if epoch==1 and j==0:assert pred.equal((y+d).clamp(0,255))
            val=[];cts=[]
            for p,t,z in zip(pred.chunk(2),target.chunk(2),zone.chunk(2)):
                loss,x=loss_map(p,t,z)
                val.append(loss);cts.append(x.detach())
            ((val[0]+val[1])*.5).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            accum+=torch.stack(cts)
        result=accum.cpu().tolist()
        def quality(t):
            x,mse,p,total=t
            return dict(all_db=10*math.log10(65025*total/x),core_db=10*math.log10(65025*p/mse)if p and mse else None,pixels=int(p))
        entry=dict(epoch=epoch,lr=lr,seconds=now()-tick,blind=quality(result[0]),side=quality(result[1]))
        stats.append(entry)
        print('filter',epoch,round(entry['seconds'],3),'s','predicted-core training',entry['blind']['core_db'],entry['side']['core_db'],flush=True)
        if epoch%10==0 or epoch==limit:
            state=dict(model=net.state_dict(),epoch=epoch,width=24,train_count=n)
            file=out/('epoch_%03d.pt'%epoch)
            checkpoint(state,file)
            save_text(out/'history.json',stats)
            if not smoke:checkpoint(dict(epoch=epoch,model=state['model'],optimizer=optimizer.state_dict(),settings=settings,stats=stats),resume)
    if not smoke:
        file=out/'epoch_100.pt';copy=load_filter(file,DEVICE)
        with torch.no_grad():
            y,d,m,_,_=mini(items,spots,range(4),np.random.default_rng(SEED))
            assert net(y,d,m).equal(copy(y,d,m))
            assert copy(y).equal(copy(y,torch.zeros_like(y),torch.zeros_like(m)))
        save_text(out/'model.json',dict(sha=sha(file.read_bytes()),parameters=params,train=n))
        print('frozen at epoch 100',sha(file.read_bytes()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    train(**vars(p.parse_args()))
