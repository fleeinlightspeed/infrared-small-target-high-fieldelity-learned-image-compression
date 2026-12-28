"""Controlled late-edit diagnostic on the merged validation images only.

Use cap=32 even for short prefixes. Freeze full paths, including any
continuations after STOP, *before* recording reconstruction or GT. Compare
the same number of edits by every model from the same P-prefix states.
These are controlled counterfactuals, not the deployed inference algorithm.
"""
import argparse
import math
from pathlib import Path
import torch
from shared28 import (BASE,CAP,WORK,P_SHA,read,digest,fix_precision,from_checkpoint,
                      save,write,stamp,unpack)
from protocol28 import policy_path
from dev28 import Validator,Model,DEVICE,no_synthesis,label,luma,now,sha
from visits28 import force32

GRID=(0,1,2,4,8,12,16,20,24,28,32)
STARTS=(4,8,16,24)
HORIZON=4


def move_state(q,path):
    out=q.contiguous().clone()
    assert len({k for k,d in path})==len(path)
    for k,d in path:
        assert 0<=k<q.numel() and abs(d)==1
        out.view(-1)[k]+=d
    return out


def follow(model,inp,prefix,steps):
    scene=model.prepare(inp)
    q=move_state(scene.q0,prefix)
    path=[]
    earliest=steps
    for t in range(steps):
        pred=model.predict(scene,q,CAP)
        val,j=pred.logits.flatten(1).max(1)
        assert val.isfinite().item()
        if pred.stop.item()>=0:
            earliest=min(earliest,t)
        ix,d=unpack(j)
        path.append([int(ix),int(d)])
        q=move_state(q,path[-1:])
    assert (q!=scene.q0).sum().item()==len(prefix)+steps
    return path,earliest


def roster(names):
    policies={'P':BASE/'stop/chosen.pt'}
    reports={'P':read(WORK/'val_P.json')['rows']}
    assert digest(policies['P'])==P_SHA
    for tag in names:
        if tag=='GRPO':
            root=WORK/'grpo'
            chosen=read(root/'selection.json')['best']
            path=root/chosen['trial']
            policies[tag]=path/f"block_{chosen['block']:04d}.pt"
            assert digest(policies[tag])==chosen['sha']
            reports[tag]=read(path/f"validation_{chosen['block']:04d}.json")['rows']
            continue
        folder=WORK/tag
        lock=read(folder/'selection.json')
        policies[tag]=policy_path(folder,lock['best'])
        assert digest(policies[tag])==lock['best_sha']
        reports[tag]=read(folder/'epochs'/('epoch_%03d.json'%lock['best']))['rows']
    return policies,reports


@torch.no_grad()
def run(names,out):
    fix_precision()
    paths,expected=roster(names)
    students={tag:from_checkpoint(f,DEVICE) for tag,f in paths.items()}
    model=Model('L')
    val=Validator(model)
    t0=now()
    spec=dict(sha={tag:digest(f) for tag,f in paths.items()},cap=CAP,grid=GRID,
              starts=STARTS,horizon=HORIZON,script=digest(__file__),records=[])
    for i,(n,(inp,z,ref)) in enumerate(zip(val.names,val.examples)):
        hook=model.net.g_s.register_forward_pre_hook(no_synthesis)
        try:
            full={}; common={}
            packets={():ref}
            def code(path):
                key=tuple(sorted(tuple(a) for a in path))
                if key not in packets:
                    packets[key]=val.coder.encode(move_state(inp.q,path),z)
                packet=packets[key]
                return dict(length=len(path),trial_bytes=len(packet),base_bytes=len(ref),
                            trial_sha=sha(packet),fallback=len(packet)>len(ref))
            for tag,pi in students.items():
                trail,q,stop=force32(pi,inp)
                original=expected[tag][i]
                assert original['name']==n and stop==original['attempted']
                assert trail[:stop]==original['action_list']
                assert q.equal(move_state(inp.q,trail))
                # These three fixed offsets are separate diagnostics. Never
                # choose one of the three based on measured reconstruction.
                variants={str(delta):code(trail[:min(CAP,max(0,stop+delta))])
                          for delta in (-HORIZON,0,HORIZON)}
                assert variants['0']['trial_sha']==original['trial_sha']
                assert variants['0']['fallback']==(original['reason']=='bytes')
                full[tag]=dict(path=trail,stop=stop,offsets=variants)
            for k in STARTS:
                prefix=full['P']['path'][:k]
                control={}
                for tag,pi in students.items():
                    tail,stop=follow(pi,inp,prefix,HORIZON)
                    if tag=='P':
                        assert tail==full['P']['path'][k:k+HORIZON]
                    control[tag]=dict(tail=tail,stop=stop)
                common[str(k)]=control
        finally:
            hook.remove()
        mask=label(val.masks,n)[0,0].bool().cpu().numpy()
        predicted=inp.roi[0,0].bool().cpu().numpy()
        gray=luma(inp.image)[0].double()
        cache={}
        def measure(path):
            key=tuple(sorted(tuple(a) for a in path))
            if key not in cache:
                q=move_state(inp.q,path)
                xhat=model.run(q,z)[0]
                sq=(gray-luma(xhat)[0].double()).square().cpu().numpy()
                cache[key]=dict(sse=float(sq[mask].sum()),bg=float(sq[~mask].sum()),
                                predicted=float(sq[predicted].sum()))
            return cache[key]
        for tag,raw in full.items():
            lengths={v['length'] for v in raw['offsets'].values()}
            raw['at']={str(k):measure(raw['path'][:k]) for k in sorted(set(GRID)|lengths)}
            assert abs(raw['at']['0']['sse']-expected[tag][i]['base_sse'])<1e-5
            assert abs(raw['at'][str(raw['stop'])]['sse']-expected[tag][i]['trial_sse'])<1e-5
        for k in STARTS:
            prefix=full['P']['path'][:k]
            for tag,r in common[str(k)].items():
                r['end']=measure(prefix+r['tail'])
        spec['records'].append(dict(name=n,own=full,common=common))
        if i%8==7:
            stamp('DIAGNOSTIC',i+1,len(val.names),'seconds',round(now()-t0,2))
    assert not out.exists() and len(spec['records'])==80
    write(out,spec)
    stamp('DIAGNOSTIC_DONE',out,digest(out))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.weights,a.out)
