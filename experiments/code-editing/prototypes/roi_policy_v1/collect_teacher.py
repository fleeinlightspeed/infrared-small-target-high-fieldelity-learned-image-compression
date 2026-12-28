"""Materialize G32 demonstrations and input tensors separately. Never read GT."""
import argparse
from collections import Counter
import json
import time
from pathlib import Path
import sys

import torch
from labels import FROZEN_SHA, digest, groups, labels, read_dev

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from base import DEVICE, Model, sha
from pack import Coder
from policy_data import partitions, train_images
from response_codec import encode_policy
from response_infer import load_policy
from seq_reinforce import prepare


@torch.no_grad()
def run(a):
    names=groups()
    assert set(names['fit']+names['val']+names['hold']).isdisjoint(partitions()['test'])
    assert digest(a.config)==FROZEN_SHA
    dev=read_dev(a.paths,a.reference)
    assert set(names['val']+names['hold'])==set(dev)
    model,db=Model('L'),train_images()
    coder=Coder(model)
    actor,opts,templates=load_policy(a.config,'G32',root=Path('.'))
    assert opts.steps==32 and opts.world=='gradient'
    a.out.mkdir(exist_ok=True,parents=True)
    meta=dict(config_sha=digest(a.config),history_sha=digest(a.paths),
              split_sha=digest('large/split.json'),reference_sha=digest(a.reference),
              script_sha=digest(__file__),torch=str(torch.__version__),device=DEVICE,
              gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None)
    manifest=a.out/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==meta
    else:
        manifest.write_text(json.dumps(meta,indent=2))
    print('BEGIN',meta,flush=True)
    # Verify two dev examples against historical labels before a long fit run.
    todo=[('val',n) for n in names['val'][:2]]
    todo+=[('fit',n) for n in names['fit']]
    todo+=[('val',n) for n in names['val'][2:]]+[('hold',n) for n in names['hold']]
    t0=time.monotonic()
    stats=Counter()
    all_labels={}
    for k,(group,name) in enumerate(todo):
        if a.limit and k>=a.limit:
            break
        directory=a.out/group
        directory.mkdir(exist_ok=True)
        key=Path(name).stem
        cache=directory/(key+'.pt')
        record=directory/(key+'.json')
        if record.exists():
            lab=json.loads(record.read_text())
            assert cache.exists() and lab['name']==name and lab['cache_sha']==digest(cache)
        else:
            s,r,h=prepare(model,db,name)
            base=coder.encode(s.q,r)
            if group=='fit' or k<2:
                path=[]
                packet,chosen,info=encode_policy(model,coder,s,r,h,base,actor,opts,
                                                 templates=templates,path_log=path)
                lab=dict(**labels(info,path),original_sha=sha(base),teacher_sha=sha(packet),
                         base_size=len(base),size=len(packet))
                assert len(packet)<=len(base)
                if k<2:
                    print('dev check',name,lab==dev[name],flush=True)
                    assert lab==dev[name],(name,lab,dev[name])
            else:
                lab=dev[name].copy()
                assert sha(base)==lab['original_sha']
            q=s.q.clone().contiguous()
            for ix,sign in lab['moves']:
                q.view(-1)[ix]+=sign
            if group=='fit' or k<2:
                assert q.equal(chosen)
            else:
                assert sha(coder.encode(q,r))==lab['teacher_sha']
            assert (q!=s.q).sum().item()==len(lab['moves'])
            # q0 is recovered by rounding full precision y. Store original RGB pixels losslessly.
            assert s.y.round().equal(s.q) and ((s.image*255).round()/255).equal(s.image)
            inp=dict(image=(s.image*255).round().byte(),roi=s.core.bool(),y=s.y,mu=s.mu,sigma=s.sigma,hyper=r)
            assert all(t.isfinite().all() for t in inp.values())
            torch.save({k:v[0].detach().cpu().contiguous().clone() for k,v in inp.items()},cache.with_suffix('.part'))
            cache.with_suffix('.part').replace(cache)
            lab.update(name=name,group=group,cache_sha=digest(cache))
            record.with_suffix('.tmp').write_text(json.dumps(lab))
            record.with_suffix('.tmp').replace(record)
        stats[group+'_'+lab['reason']]+=1
        stats[group+'_edits']+=len(lab['moves'])
        stats[group+'_stop']+=int(lab['stop'])
        all_labels[name]=lab
        if k<6 or (k+1)%25==0 or k+1 in (585,599,len(todo)):
            print(k+1,len(todo),group,name,round(time.monotonic()-t0,1),dict(stats),flush=True)
    if len(all_labels)==663:
        (a.out/'labels.json').write_text(json.dumps(all_labels))
        (a.out/'summary.json').write_text(json.dumps(dict(stats),indent=2))
        print('COMPLETE',digest(a.out/'labels.json'),dict(stats),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--paths',type=Path,default=Path('overnight-1227/path_G32/path.csv'))
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    run(p.parse_args())
