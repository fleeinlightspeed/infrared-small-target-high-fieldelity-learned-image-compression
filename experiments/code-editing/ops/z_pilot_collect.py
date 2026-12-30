"""A single capped, teacher-forced Z diagnostic. Run at the private FTIC data root."""
import argparse
import json
from pathlib import Path
import os
import torch

from base import DEVICE, HERE, Model, now, sha
from pack import Coder
from block_data import split, init_jobs
from policy_data import train_images
from balance import Balance
from dynamic_codec import make_scene, load_manifest
from dynamic_geometry import block_header, bit_count
from dynamic_spatial import predict
from reduced_proxy import load_proxy
from reduced_delta import load_delta
from template_world import convolutional_gradient
from impulse import pad_support, pack_support
from action_bank import propose, regions
from search import luma
from edit_world import begin, observe, weighted
from response_policy import current_features, static_features

STEPS = 16
FIT, HOLD = 16, 8
DIRECT, SAVE = 128, 16
CHUNK = 24
EPS = 1.e-4


def price(dr):
    return .075 * dr + .30 * (dr+2).relu() + 1.8 * (dr-8).relu()


def measure(z, cands, base):
    d, b, r, _ = z.measure(cands)
    obj = d-base[0] + .002*(b-base[1])
    dr = r-base[2]
    score = obj + .075*dr + .30*(dr+2).relu() + 1.8*(dr-8).relu()
    assert torch.isfinite(score).all()
    return torch.stack((score, obj, dr), -1)


def actions_of(q, cand):
    diff = (cand-q).flatten(1)
    assert (diff.abs().sum(1) <= 1).all()
    return torch.stack([diff.abs().argmax(1),diff.sum(1).long()],1)


def inputs(net, scene, q, anchor, refiner, templates, omit, remaining, base_bits):
    # Teacher score, true error, true gradient and candidate identities are excluded.
    s = scene.state
    masks = regions(s)
    mu, sigma, corr = net.tca(scene.h, q)
    state = s._replace(q=q, mu=mu, sigma=sigma)
    lum = luma(s.image)
    if torch.equal(q, s.q):
        err, full = anchor[2], None
    else:
        err, var = refiner(anchor, scene, lum, q, corr, templates)
        full = (err.square()+var).sum()
    grad = convolutional_gradient(err,masks,templates[0])
    # On a stall omit only the student's own previous direct proposals.
    a = propose(net,state,grad,DIRECT,SAVE,omit)
    if omit.any():
        used = torch.zeros_like(omit)
        used.flatten()[a['ids'][:DIRECT][a['valid'][:DIRECT]]] = True
        saving = propose(net,state,grad,0,SAVE,used)
        a = {k: torch.cat((v[:DIRECT], saving[k])) for k,v in a.items()}
    act = {k:v[None] for k,v in a.items()}
    header = block_header(q,a['ids'],a['delta'])[None]
    support = pad_support([pack_support(err,masks)])
    table = predict(support,act,header,templates,16,(lum+err).clamp(0,255))
    initial = (masks*err[:,None].square()).sum((2,3))
    if full is not None:
        initial[:,3] = full
    bits = bit_count(net,state)
    table.update(act,initial=initial,area=masks.sum((2,3)),base_rate=bits[:,None])
    obs = observe(table,torch.arange(DIRECT+SAVE,device=q.device))
    st = begin(obs)
    spent = bits-base_bits
    st = st._replace(spent=spent[:,None])
    x = current_features(obs,st,static_features(obs),remaining)[0,0]
    change = st.change[0,0].T
    # Z initializes last=0 for the baseline; its analytic price(0) is +0.6.
    previous_price = 0. if torch.equal(q,s.q) else price(spent)
    rule = weighted(change)+.002*change[:,3]+price(spent+obs.rate[0])-previous_price
    keys = torch.stack([a['ids'],a['delta'].long()],1)
    valid = a['valid']
    assert x.shape == (DIRECT+SAVE,28) and torch.isfinite(x).all()
    assert torch.isfinite(rule[valid]).all()
    return keys,valid,x,rule


def probe(z,q,base,keys,valid,zkeys,zvalues):
    # Reuse exactly matching Z measurements for the intersection. Additional probes
    # are validation labels only and never affect the teacher, candidate bank or fit.
    vals = torch.full((len(keys),3),float('nan'),device=q.device)
    overlap = (keys[:,None]==zkeys[None]).all(-1)
    shared = valid & overlap.any(-1)
    vals[shared] = zvalues[overlap[shared].long().argmax(1)]
    extra, = (valid & ~shared).nonzero(as_tuple=True)
    for ix in extra.split(CHUNK):
        if not len(ix):
            continue
        cand = q.repeat(len(ix),1,1,1)
        cand.flatten(1)[torch.arange(len(ix),device=q.device),keys[ix,0]] += keys[ix,1]
        vals[ix] = measure(z,cand,base)
    assert torch.isfinite(vals[valid]).all()
    return vals, len(extra)


def deliver(z,pool):
    # Same ordering, de-duplication and byte guard as Balance.run.
    few = sorted(pool,key=lambda u:u[0])
    order = few[:3]+[v for v in few if v[1]<=0][:4]+[v for v in few if v[1]<=-4][:4]+few[:16]
    tried = set()
    for _, dr, obj, q, step, j in order:
        if (obj,dr) in tried or len(tried)>=12:
            continue
        tried.add((obj,dr))
        f = z.pack(q)
        if len(f)<=len(z.frame):
            return f,q,step,j,len(tried)
    return z.frame,z.q,-1,-1,len(tried)


@torch.no_grad()
def sample(m,coder,db,templates,predictor,refiner,name,fold):
    start = now()
    net = m.net
    x,core,box = db.read([name])
    z = Balance(net,x,box,core.bool(),coder.tmp)
    scene = make_scene(m,coder,x,core,box,reuse=True)
    assert torch.equal(scene.state.q,z.q) and scene.packet==z.frame
    q = z.q
    base = [v.item() for v in z.measure(q)]
    base_bits = bit_count(net,scene.state)
    assert abs(base_bits.item()-base[2]) < .02
    omit_z = torch.zeros_like(q,dtype=torch.bool)
    omit_s = torch.zeros_like(omit_z)
    pool,rows = [],[]
    stall,last,extras = 0,0.,0
    if core.any():
        anchor = (q,scene.corr,predictor(scene,templates[0]))
        for t in range(STEPS):
            keys,valid,features,rule = inputs(net,scene,q,anchor,refiner,templates,omit_s,STEPS-t,base_bits)
            with torch.enable_grad():
                v = q.detach().requires_grad_(True)
                mu,sigma,corr = net.tca(z.h,v)
                rec = net.g_s(v+.5*corr.tanh()).clamp(0.,1.)
                err = (luma(rec)-z.gray).square()
                grad, = torch.autograd.grad((err*(z.weights+.002)).sum(),v)
            direct,idx = z.options(q,grad,16,omit_z)
            omit_z.flatten()[idx] = True
            saving = z.savings(q,grad,mu,sigma,8)
            cand = torch.cat([direct,saving])
            zkeys = actions_of(q,cand)
            zval = measure(z,cand,base)
            best = int(zval[:,0].argmin())
            take = best if zval[best,0].item() < last-EPS else -1
            for j,(_,o,r) in enumerate(zval.tolist()):
                if o<0 and r<=12:
                    pool.append((o+.08*r,r,o,cand[j:j+1].clone(),t,j))
            row = dict(step=t,last=last,stall=stall,choice=take)
            for label,val in dict(keys=keys,valid=valid,x=features,rule=rule,zkeys=zkeys,zval=zval).items():
                row[label] = val.cpu()
            if fold=='hold':
                truth,extra = probe(z,q,base,keys,valid,zkeys,zval)
                row['truth'] = truth.cpu()
                extras += extra
            rows.append(row)
            if take>=0:
                assert zkeys[take,1].abs().item()==1
                q = cand[take:take+1].clone()
                last = zval[take,0].item()
                stall = 0
                omit_z.zero_()
                omit_s.zero_()
            else:
                stall += 1
                omit_s.flatten()[keys[:DIRECT,0][valid[:DIRECT]]] = True
                if stall>=3:
                    break
    f,chosen,step,j,tries = deliver(z,pool)
    replay = z.q.clone()
    for t,row in enumerate(rows[:step+1]):
        a = j if t==step else row['choice']
        if a>=0:
            ix,sign = row['zkeys'][a].tolist()
            replay.flatten()[ix] += sign
    assert torch.equal(replay,chosen)
    coded,im = coder.checked(chosen,scene.r)
    assert coded==f and len(f)<=len(z.frame)
    final = ((luma(im)-z.gray).square()*z.weights).sum().item()
    return dict(name=name,fold=fold,rows=rows,seconds=now()-start,extra=extras,
                base_bytes=len(z.frame),bytes=len(f),base_roi=base[0],roi=final,
                final_step=step,final_candidate=j,tries=tries,sha256=sha(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    root = args.out
    root.mkdir(parents=True,exist_ok=True)
    assert DEVICE == 'cuda' and __debug__
    folds = split()
    names = [('fit',n) for n in folds['fit'][:FIT]]+[('hold',n) for n in folds['hold'][:HOLD]]
    assert len(set(n for _,n in names))==FIT+HOLD
    job = init_jobs()[False]
    for k,h in [('predictor','sha256'),('refiner','refiner_sha256')]:
        assert sha(Path(job[k]).read_bytes()) == job[h]
    info = dict(names=names,steps=STEPS,direct=DIRECT,saving=SAVE,teacher=[16,8],full_cap=False,
                code_sha=sha(Path(__file__).read_bytes()),config_sha=sha(args.config.read_bytes()),
                predictor=job['sha256'],refiner=job['refiner_sha256'],torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                files={f:sha((HERE/'src'/f).read_bytes()) for f in ('search.py','balance.py',
                       'action_bank.py','dynamic_spatial.py','response_policy.py','reduced_delta.py')})
    path = root/'plan.json'
    content = json.dumps(info,indent=2)
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)
    print('fixed plan',names,info['gpu'],flush=True)
    m = Model('L')
    coder,db = Coder(m),train_images()
    _,opts,templates = load_manifest(args.config,Path.cwd(),'R4')['R4']
    assert opts.spatial and len(templates)==3
    predictor,refiner = load_proxy(job['predictor'],DEVICE),load_delta(job['refiner'],DEVICE)
    for i,(fold,name) in enumerate(names):
        dest = root/f'{i:02}.pt'
        if dest.exists():
            continue
        res = sample(m,coder,db,templates,predictor,refiner,name,fold)
        tmp = dest.with_suffix('.temp')
        torch.save(res,tmp)
        os.replace(tmp,dest)
        print(i+1,fold,name,'steps',len(res['rows']),'extra',res['extra'],'seconds',round(res['seconds'],2),
              'bytes',res['base_bytes'],res['bytes'],'tries',res['tries'],flush=True)
    print('completed 24 images',flush=True)


if __name__=='__main__':
    main()
