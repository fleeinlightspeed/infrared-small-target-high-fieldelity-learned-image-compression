"""Replay disputed predicted checkpoints without consulting any ground-truth label."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

import reduced_roi
from base import DEVICE,Images,Model,sha
from dynamic_codec import load_manifest
from dynamic_graph import enable
from edit_world import weighted
from eval_reduced_dynamic import encode
from pack import Coder
from reduced_delta import load_delta
from reduced_proxy import load_proxy
from search import luma


@torch.no_grad()
def replay(a):
    cfg=json.loads((a.folder/'config.json').read_text())
    entries={j['name']:j for j in cfg['jobs']}
    raw=[entries[n] for n in a.methods]
    assert all(j['policy']=='R4' and j['observation'] in ('zero','adaptive') for j in raw)
    jobs=raw+[dict(j,name=j['name']+'_stable',stable_ties=True) for j in raw]
    predictors={}
    for j in raw:
        for key,lock,load in [('predictor','sha256',load_proxy),('refiner','refiner_sha256',load_delta)]:
            path=Path(j[key])
            assert sha(path.read_bytes())==j[lock]
            if str(path) not in predictors:
                predictors[str(path)]=load(path,DEVICE)
    policies={'R4':enable(load_manifest(a.config,Path.cwd(),method='R4')['R4'])}
    model,db=Model('L'),Images()
    coder=Coder(model)
    a.out.mkdir(parents=True,exist_ok=False)
    decisions=[]
    original=reduced_roi.checkpoint
    def capture(points,base,reserve,*,stable=False):
        result=original(points,base,reserve,stable=stable)
        scores=weighted(torch.stack([p[1] for p in points]))
        bits=torch.stack([p[2].reshape(()) for p in points])
        valid=(scores<weighted(base))&torch.isfinite(scores)
        safe=valid&(bits<=-reserve)
        considered=safe if safe.any() else valid
        allowed=[i for i in range(len(points)) if considered[i]]
        best=float(scores[allowed].min()) if allowed else 0.
        decisions.append(dict(base=float(weighted(base)),scores=scores.cpu().tolist(),
                              bits=bits.cpu().tolist(),steps=[p[3] for p in points],
                              paths=[sha(p[0].int().contiguous().cpu().numpy().tobytes()) for p in points],
                              allowed=allowed,chosen=next(i for i,p in enumerate(points) if p is result),
                              tied_epsilon=16*torch.finfo(scores.dtype).eps*max(abs(best),1.),
                              stable=stable))
        return result
    reduced_roi.checkpoint=capture
    normal=torch.backends.cudnn.deterministic
    try:
        for index in a.indices:
            name=cfg['names'][index]
            src={v['method']:v for v in json.loads((a.folder/'frames'/f'{index:04d}.json').read_text())}
            records=[]
            torch.backends.cudnn.deterministic=normal
            decoded={}
            for job in raw:
                k=job['name']
                packet=(a.folder/'frames'/f'{index:04d}_{k}.flx').read_bytes()
                assert sha(packet)==src[k]['sha']
                q,_,rec,_,_=coder.decode(packet)
                assert sha(luma(rec)[0].contiguous().cpu().numpy().tobytes())==src[k]['luma_sha']
                # Quantized values are integers. Canonicalize the sign of floating-point zero.
                assert q.equal(q.round())
                decoded[k]=sha(q.int().contiguous().cpu().numpy().tobytes())
            data=db.read([name])
            for setting in (False,True):
                torch.backends.cudnn.deterministic=setting
                for trial in range(a.rounds):
                    decisions.clear()
                    outputs,_=encode(model,coder,policies,*data,trial,jobs,predictors,True)
                    assert len(decisions)==len(jobs)
                    plain=sha(outputs.pop('L')[0])
                    for (k,(frame,_,info)),decision in zip(outputs.items(),decisions,strict=True):
                        assert info['reconstructions']==0 and info['observation']=='zero'
                        assert decision['stable']==k.endswith('_stable')
                        assert info['attempted']==decision['steps'][decision['chosen']]
                        records.append(dict(name=name,index=index,method=k,trial=trial,
                            cudnn_deterministic=setting,packet=sha(frame),size=len(frame),baseline=plain,
                            archived=src[k.removesuffix('_stable')]['sha'],archived_L=src['L']['sha'],
                            archived_q=decoded[k.removesuffix('_stable')],
                            archived_count=src[k.removesuffix('_stable')]['edits'],
                            calls=info['reconstructions'],attempted=info['attempted'],
                            predicted_delta=info['predicted_delta'],difficulty=info['difficulty'],**decision))
            (a.out/f'{index:04d}.json').write_text(json.dumps(records,indent=2,allow_nan=False))
            for flag in [False,True]:
                for stable in [False,True]:
                    g=[r for r in records if r['stable']==stable and r['cudnn_deterministic']==flag]
                    print(name,'deterministic cudnn',flag,'stable ties',stable,dict(Counter(r['attempted'] for r in g)),
                          'distinct paths',len({tuple(r['paths']) for r in g}),
                          'packets',len({r['packet'] for r in g}),flush=True)
    finally:
        reduced_roi.checkpoint=original
        torch.backends.cudnn.deterministic=normal
    record=dict(indices=a.indices,names=[cfg['names'][i] for i in a.indices],jobs=jobs,rounds=a.rounds,
                source=sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__))
    (a.out/'run.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('config','folder','out'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--indices',type=int,nargs='+',required=True)
    p.add_argument('--rounds',type=int,default=10)
    p.add_argument('--methods',nargs='+',default=['R4_roi_zero_scaled','R4_roi_adapt25','R4_roi_adapt50'])
    replay(p.parse_args())
