"""DAgger-style supervision. Query the frozen G32 actor on actual student states.

Teacher code, gradients and reconstruction never enter the deployed policy.
Only the initial expert transition at a freshly refreshed state is distilled.
"""
import argparse
from pathlib import Path
import json
import random
import sys
import time
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'roi_joint'), str(HERE.parents[1]/'src')]
import joint
from joint import action_id, Inputs
from labels import groups, FROZEN_SHA, digest
from base import Model, DEVICE
from policy_data import train_images
from response_infer import load_policy
from seq_reinforce import prepare, estimated_bits
from template_world import template_state
from edit_world import observe, begin
from response_policy import valid_moves, current_features, static_features
import action_bank


def choose_times(n, cap, samples, rng, initial):
    """Sample distinct noninitial states, retaining a state with premature STOP."""
    stop = n < cap
    last = n if stop else n-1
    times = {0} if initial else set()
    if stop and n:
        times.add(n)
    k = min(max(samples-int(stop), 0), max(n-1, 0))
    # Disjoint intervals give early, middle and late states equal opportunity.
    for j in range(k):
        times.add(rng.randint(1+j*(n-1)//k, (j+1)*(n-1)//k))
    assert all(0 <= t <= last for t in times)
    return sorted(times)


@torch.no_grad()
def visit(student, s, cap):
    inp = Inputs(s.image, s.core, s.y, s.q, s.mu, s.sigma)
    final, moves = student.rollout(inp, cap)
    path = [[int(m.index[0]),int(m.delta[0])] for m in moves if m.delta[0]]
    assert len(set(i for i,d in path)) == len(path) <= cap
    assert all(0 <= i < 81920 and abs(d)==1 for i,d in path)
    assert torch.equal(final, update(s.q,path))
    return path


def update(base, path):
    if not path:
        return base
    q = base.clone()
    if path:
        index,sign = torch.as_tensor(path, device=base.device).T
        q[0,index//256,(index//16)%16,index%16] += sign.to(base)
    return q


@torch.no_grad()
def query(net, s0, q, h, r0, remaining, expert):
    actor, opts, templates = expert
    used = q.ne(s0.q)
    s = s0
    if q is not s0.q:
        mu, sigma, _ = net.tca(h,q)
        s = s0._replace(q=q, mu=mu, sigma=sigma)
    # Keep the teacher's own sensitivity as an optional training signal. Never
    # do an extra decode or call an annotation reader to obtain these values.
    captured = []
    original = action_bank.sensitivity
    def record(*args):
        err,grad = original(*args)
        captured.append(grad.detach())
        return err,grad
    with patch.object(action_bank,'sensitivity',record):
        table, error = template_state(net,s,h,used,opts,templates,with_error=True)
    obs = observe(table, torch.arange(72,device=q.device))
    state = begin(obs)
    state = state._replace(spent=state.spent + (obs.base_rate-r0))
    period = min(opts.refresh,remaining)
    mask = valid_moves(obs,state,period)
    z = actor(current_features(obs,state,static_features(obs),period),mask)[0,0]
    pos, sign = obs.ids[0].long(), obs.delta[0].long()
    ok = z[1:].isfinite()
    assert (ok | z[1:].isneginf()).all() and z[0].isfinite()
    assert torch.equal(ok,mask[0,0]) and (sign[ok].abs()==1).all()
    assert len(pos[ok].unique())==int(ok.sum()) and not used.flatten()[pos[ok]].any()
    idx = action_id(pos,sign).masked_fill(~ok,0).int()
    grad, = captured
    assert grad.isfinite().all() and grad.abs().max()<65000
    # Only retain the detector ROI and 1-pixel halo for residual diagnostics.
    region = torch.nn.functional.max_pool2d(s.core.float(),3,1,1).bool()
    return dict(ids=idx.cpu(), logits=z[1:].cpu(), stop_logit=z[0].cpu(),
                stop=z.argmax().eq(0).cpu(), spent=state.spent.reshape(()).cpu(),
                grad=grad[0].half().cpu(), error=error.reshape_as(region)[region].cpu())


def check_origin(row, soft):
    assert row['spent'].abs() < 1.e-4
    z=row['logits']
    ref=soft['logits'][0]
    same=bool(not row['stop'] and row['ids'][z.argmax()]==soft['ids'][0,ref.argmax()])
    equal=torch.equal(row['ids'],soft['ids'][0]) and torch.equal(z.isfinite(),ref.isfinite())
    diff=max((z[z.isfinite()]-ref[ref.isfinite()]).abs().max().item(),
             abs(float(row['stop_logit']-soft['stop_logits'][0]))) if equal else None
    return dict(same=same,support=equal,max_abs=diff)


@torch.no_grad()
def run(a):
    root=a.out
    root.mkdir(exist_ok=True, parents=True)
    assert digest(a.config)==FROZEN_SHA
    ref=json.loads((a.cache/'labels.json').read_text())
    split=groups()
    model,db=Model('L'),train_images()
    expert=load_policy(a.config,'G32',root=Path('.'))
    opts=expert[1]
    assert (opts.direct,opts.saving,opts.world,opts.steps,opts.refresh,opts.max_passes)==(64,8,'gradient',32,8,4)
    if a.old:
        student=joint.from_checkpoint(a.student,DEVICE)
    else:
        from markov import from_checkpoint
        student=from_checkpoint(a.student,DEVICE)
    names=[n for g in a.groups for n in split[g] if ref[n]['moves']]
    if a.limit:
        names=names[:a.limit]
    assert not set(names).intersection(split['hold'])
    meta=dict(student=digest(a.student), config=FROZEN_SHA, labels=digest(a.cache/'labels.json'),
              code=digest(__file__), policy=digest(joint.__file__ if a.old else HERE/'markov.py'),
              groups=a.groups, names=names, seed=a.seed, initial=a.initial, samples=a.samples, caps=a.caps,
              torch=str(torch.__version__),old=a.old)
    if (root/'manifest.json').exists():
        assert json.loads((root/'manifest.json').read_text())==meta
    else:
        (root/'manifest.json').write_text(json.dumps(meta,indent=2))
    print('Collect',len(names),root,meta['student'],flush=True)
    start=time.monotonic()
    totals={g:dict(images=0,states=0,origins=0,stops=0,student_stop=0,matches=0) for g in a.groups}
    for j,name in enumerate(names):
        row=ref[name]
        g=row['group']
        assert name in split[g] and g in a.groups
        out=root/g/Path(name).with_suffix('.pt')
        out.parent.mkdir(exist_ok=True)
        rng=random.Random(str(a.seed)+'_'+name)
        cap=rng.choice(a.caps)
        if out.exists():
            item=torch.load(out, map_location='cpu',weights_only=True)
            assert item['name']==name and item['cap']==cap and item['student']==meta['student']
        else:
            s0,z,h=prepare(model,db,name)
            assert s0.core.any()
            path=visit(student,s0,cap)
            times=choose_times(len(path),cap,a.samples,rng,a.initial)
            r0=estimated_bits(model.net,s0)[:,None]
            records=[]
            check=None
            for t in times:
                q=update(s0.q,path[:t])
                assert int(q.ne(s0.q).sum())==t
                obs=query(model.net,s0,q,h,r0,cap-t,expert)
                if t==0 and cap>=8:
                    base=torch.load(a.soft/g/out.name,map_location='cpu',weights_only=True)
                    check=check_origin(obs,base)
                    if not check['same'] or not check['support']:
                        print('ORIGIN_DIFFERENCE',name,check,flush=True)
                records.append(obs)
            item=dict(name=name,cap=cap,student=meta['student'],path=path,times=times,check=check)
            if records:
                item.update({k:torch.stack([r[k] for r in records]) for k in records[0]})
            torch.save(item,out.with_suffix('.part'))
            out.with_suffix('.part').replace(out)
        t=totals[g]
        t['images']+=1
        t['states']+=len(item['times'])
        t['origins']+=int(0 in item['times'])
        t['student_stop']+=int(len(item['path'])<cap)
        for k,u in enumerate(item['times']):
            stopped=bool(item['stop'][k])
            t['stops']+=int(stopped)
            if u==len(item['path']):
                match=stopped
            else:
                i,d=item['path'][u]
                match=not stopped and (i%256*640+i//256*2+int(d>0))==int(item['ids'][k,item['logits'][k].argmax()])
            t['matches']+=int(match)
        if j<3 or (j+1)%16==0 or j+1==len(names):
            print(j+1,len(names),g,t,round(time.monotonic()-start,2),flush=True)
    if a.initial and min(a.caps)>=8:
        checks=[torch.load(root/ref[n]['group']/Path(n).with_suffix('.pt'),weights_only=True,
                           map_location='cpu')['check'] for n in names]
        audit=dict(total=len(checks),same=sum(r['same'] for r in checks),
                   support=sum(r['support'] for r in checks),
                   max_abs=max((r['max_abs'] for r in checks if r['support']),default=None))
        (root/'initial_check.json').write_text(json.dumps(audit,indent=2))
        print('CHECK',audit,flush=True)
        assert audit['same']==len(checks) and audit['support']==len(checks) and audit['max_abs']<.005
    status=dict(totals=totals,manifest=digest(root/'manifest.json'),seconds=time.monotonic()-start)
    if not a.limit:
        (root/'complete.json').write_text(json.dumps(status,indent=2))
    print('DONE',status,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('config','cache','soft','student','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--old',action='store_true')
    p.add_argument('--initial',action='store_true')
    p.add_argument('--samples',type=int,default=4)
    p.add_argument('--seed',type=int,default=731)
    p.add_argument('--groups',choices=['fit','val'],nargs='+',default=['val','fit'])
    p.add_argument('--caps',type=int,choices=range(1,33),nargs='+',default=[32])
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    assert 1<=a.samples<=31 and len(a.groups)==len(set(a.groups))
    run(a)
