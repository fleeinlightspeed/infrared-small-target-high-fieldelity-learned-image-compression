"""Fixed-budget proxy training. Keep the shared examples and patches auditable."""
import argparse,hashlib,json,os,time
from pathlib import Path
import torch
import torch.nn.functional as F
from base import DEVICE,Model
from dynamic_codec import load_manifest
import fit_reduced_split as shared
import fit_reduced_gain as patches
import fit_reduced_latent as val
from reduced_gain import GainProxy
from reduced_split import SplitProxy
from reduced_latent import LatentProxy
from policy_data import partitions,train_images
from train_response import digest
out=Path(os.environ['O'])/'fit'
def bytes_sha(arrays):
    sha=hashlib.sha256()
    for a in arrays:
        for b in a.split(16):
            sha.update(memoryview(b.cpu().contiguous().numpy()).cast('B'))
    return sha.hexdigest()
def train(a):
    out.mkdir()
    torch.set_num_threads(2)
    start=time.monotonic()
    parts=partitions();fit=parts['train'][:583];hold=parts['train'][583:]
    assert not set(fit)&set(hold+parts['test']+parts['val'])
    torch.manual_seed(a.seed)
    backbone=Model('L')
    maps=torch.load(a.templates,map_location=DEVICE,weights_only=True)['mean']
    db=train_images()
    torch.manual_seed(a.seed)
    dev=shared.collect(backbone,db,hold,1)
    data=shared.collect(backbone,db,fit,a.views)
    del backbone
    torch.cuda.empty_cache()
    data_sha=bytes_sha(data)
    print('shared training data',data_sha,flush=True)
    torch.manual_seed(a.seed)
    model={'gain':GainProxy,'split':SplitProxy,'latent':LatentProxy}[a.model]()
    initial=None
    if not a.scratch:
        initial=digest(a.initial)
        state=torch.load(a.initial,map_location='cpu',weights_only=True)['state']
        if a.model=='gain': model.initialize(state)
        elif a.model=='split':model.anchor.load_state_dict(state)
        else:model.load_state_dict(state)
    if a.model=='split' and (a.unfreeze or a.scratch):model.anchor.requires_grad_(True)
    model.to(DEVICE)
    params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.0001)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.000015)
    metadata=dict(args=vars(a),fit=fit,hold=hold,initial=initial,templates=digest(a.templates),
                  weights=sum(v.numel() for v in model.parameters()),trainable=sum(v.numel() for v in params),
                  data_sha=data_sha,dev_sha=bytes_sha(dev),loss='gain_base',lr=.0003,eta_min=.000015,
                  sample_seed=a.seed+1,source={Path(p).name:digest(p) for p in
                       [__file__,shared.__file__,patches.__file__,val.__file__]})
    (out/'config.json').write_text(json.dumps(metadata,indent=1,default=str))
    t0=time.monotonic()
    torch.manual_seed(a.seed+1)
    rng=hashlib.sha256()
    best=float('inf')
    with (out/'learning.jsonl').open('x') as f:
        for k in range(a.steps+1):
            loss=torch.tensor(0.)
            if k:
                model.train()
                x,state=patches.sample(*data,n=a.batch)
                if k%200==1:
                    rng.update(torch.cuda.get_rng_state().numpy().tobytes())
                    rng.update(bytes_sha((x,state)).encode())
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    if a.model=='split':
                        pred,bias=model.fields(x[:,:6],state,maps)
                    else:pred=model(x[:,:6],state,maps)
                diff=pred.float()-x[:,6:7]
                d=(diff.square()+.04).sqrt()
                smooth=(F.avg_pool2d(diff,3,1,1).square()+.04).sqrt()
                weight=1.+1.5*x[:,5:6]+6*x[:,4:5]
                cost=d+.02*diff.square()+.22*smooth
                if a.aux:
                    aux=bias.float()-x[:,7:8]
                    cost=cost+.35*(aux.square()+.04).pow(.65)+.17*((diff-aux).square()+.04).pow(.65)
                loss=(cost*weight)[:,:,9:-9,9:-9].mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                decay.step()
            if k%400==0 or k in (1,100,a.steps):
                model.eval()
                metrics=val.validate(model,dev,maps)
                score=metrics['core'][0]+.3*metrics['box'][0]
                record=dict(step=k,loss=float(loss),score=score,seconds=time.monotonic()-t0,
                            elapsed=time.monotonic()-start,sample_check=rng.hexdigest(),**metrics)
                print(json.dumps(record,allow_nan=False),file=f,flush=True)
                print(k,round(score,6),metrics['core'],'elapsed',round(record['elapsed'],1),flush=True)
                if score<best:
                    best=score
                    torch.save(dict(kind=a.model,state=model.state_dict()),out/'best.pt')
    torch.save(dict(kind=a.model,state=model.state_dict()),out/'final.pt')
    print('fixed endpoint',digest(out/'final.pt'),'num samples',a.steps*a.batch,'check',rng.hexdigest(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,choices=['latent','gain','split'])
    p.add_argument('--aux',action='store_true')
    p.add_argument('--unfreeze',action='store_true')
    p.add_argument('--scratch',action='store_true')
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--steps',type=int,default=6400)
    p.add_argument('--views',type=int,default=10)
    p.add_argument('--templates',type=Path,default=Path('overnight-1227/impulse/impulses16.pt'))
    p.add_argument('--initial',type=Path,default=Path('reduced-1228tex/latent/proxy.pt'))
    a=p.parse_args()
    assert a.model=='split' or not (a.aux or a.unfreeze)
    train(a)

