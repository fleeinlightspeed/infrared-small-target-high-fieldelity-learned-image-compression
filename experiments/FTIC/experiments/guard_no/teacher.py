"""Cache per-instance errors of the frozen D model on train-only views."""
import torch,json
from train import HERE,images,get_image,get_gt,save,sha,model,INIT,BATCH
from regions import Regions
from guard import components,fields,TEACHER,flipcode

@torch.no_grad()
def precompute():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    paths=images('train')
    p=HERE.parent/'sft_acdef/D/epoch_100.pt'
    assert sha(p)==TEACHER
    ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    assert ck['epoch']==100 and ck['config']['group']=='D'
    assert ck['config']['init']==sha(INIT) and ck['config']['names']==[p.name for p in paths]
    assert ck['config']['detector_map']==sha(HERE/'train_maps.pt')
    net=model('D')
    net.load_state_dict(ck['model'],strict=True)
    net.eval().requires_grad_(False)
    del ck
    assert not any(p.requires_grad for p in net.parameters())
    roi=Regions(paths,'train','I').get()
    coords=components(torch.stack([get_gt(p) for p in paths])).cuda()
    x=torch.stack([get_image(p) for p in paths]).cuda()
    ref=[]; total=(coords>=0).any(-1).sum().item()
    for dims in ([],[2],[3],[2,3]):
        assert flipcode(dims)==len(ref)
        errors=[];hit=[]
        for i in range(0,len(paths),BATCH):
            view=lambda t:t[i:i+BATCH].flip(dims) if dims else t[i:i+BATCH]
            im=view(x).float()/255; region=view(roi)
            y=net(im,region)['x_hat']
            mse,h,n=fields(y,im,region,coords[i:i+BATCH],dims)
            errors.append(mse.cpu());hit.append(h.cpu())
        errors=torch.cat(errors);hit=torch.cat(hit)
        if not ref: full=hit
        else: assert torch.equal(full,hit)
        assert torch.isfinite(errors).all()
        print('teacher view',dims,'targets',total,'covered',int(hit.sum()),'covered MSE',float(errors[hit].mean()*255**2),flush=True)
        ref.append(errors)
    save(dict(mse=torch.stack(ref),idx=coords.cpu(),teacher=TEACHER,names=[p.name for p in paths],
              full=full,code=sha(HERE/'guard.py')),HERE/'teacher.pt')
    (HERE/'teacher.sha256').write_text(sha(HERE/'teacher.pt')+'  teacher.pt\n')
if __name__=='__main__':precompute()
