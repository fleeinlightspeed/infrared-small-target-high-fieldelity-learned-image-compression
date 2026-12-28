"""Same-GPU, single-image comparison with cached MSHNet detections, no offline scoring."""
import argparse
import json
from pathlib import Path
from statistics import mean,median
import torch
from markov import from_checkpoint
from labels import groups,digest,FROZEN_SHA
from eval_frames import choices
from base import Model,DEVICE,now,sha
from pack import Coder
from policy_data import train_images
from response_infer import load_policy
from response_codec import encode_policy
from search_student import State


@torch.no_grad()
def run(a):
    assert digest(a.config)==FROZEN_SHA
    student=from_checkpoint(a.model,DEVICE)
    teacher=load_policy(a.config,'G32',root=Path('.'))
    codec=Model('L')
    coder=Coder(codec)
    names=groups()['hold']
    refs=json.loads((a.cache/'labels.json').read_text())
    packets={(d['name'],d['method']):d for d in json.loads(a.rows.read_text())}
    db=train_images()
    rows=[]
    calls=[]
    hook=codec.net.g_s.register_forward_pre_hook(lambda *args:calls.append(1))
    try:
        for j,name in enumerate(names[:4]+names):
            x,c,box=db.read([name])
            # The encoder timing ends before any checking or file writing.
            def expert():
                before=len(calls)
                actor,opts,templates=teacher
                start=now()
                y,z=codec.enc(x,box)
                q,r=y.round(),z.round()
                base=coder.encode(q,r)
                zh=r+codec.med
                h=torch.cat((codec.net.h_mean_s(zh),codec.net.h_scale_s(zh)),dim=1)
                mu,sd,_=codec.net.tca(h,q)
                state=State(y,q,mu,sd,x,c,box)
                frame,final,info=encode_policy(codec,coder,state,r,h,base,actor,opts,
                                               templates=templates)
                info.update(seconds=now()-start,edits=int(final.ne(q).sum()))
                assert sha(frame)==refs[name]['teacher_sha']
                assert len(calls)-before==info['reconstructions']
                return [dict(name=name,method='G32',seconds=info['seconds'],rollout=None,
                             reconstructions=info['reconstructions'],refresh=info['passes'],
                             kept=info['edits'],sha=sha(frame))]
            def students():
                before=len(calls)
                order=(8,32) if j%4<2 else (32,8)
                variants={f'P_{n}':(student,n) for n in order}
                result,_=choices(codec,coder,x,c,box,variants)
                assert len(calls)==before
                entries=[]
                for k,(frame,q,meta) in result.items():
                    ref=packets[name,k]
                    assert sha(frame)==ref['sha'] and meta['action_list']==ref['action_list']
                    assert meta.get('trial_sha')==ref.get('trial_sha')
                    entries.append(dict(name=name,method=k,seconds=meta['seconds'],
                                        rollout=meta['rollout'],reconstructions=0,
                                        refresh=0,kept=ref['edits'],sha=sha(frame)))
                return entries
            recorded=students()+expert() if j%2 else expert()+students()
            if j>=4:
                rows.extend(recorded)
            if j%16==3:
                print(j-3,len(names),flush=True)
    finally:
        hook.remove()
    result={}
    for tag in ('L','G32','P_8','P_32'):
        batch=[r for r in rows if r['method']==tag]
        assert [r['name'] for r in batch]==names
        costs=[r['seconds']*1000 for r in batch]
        result[tag]=dict(mean_ms=mean(costs),median_ms=median(costs),
                         rollout_ms=mean(r['rollout']*1000 for r in batch) if tag.startswith('P') else None,
                         mean_refresh=mean(r['refresh'] for r in batch),
                         mean_reconstructions=mean(r['reconstructions'] for r in batch))
        print(tag,result[tag],flush=True)
    report=dict(gpu=torch.cuda.get_device_name(),config=FROZEN_SHA,student=digest(a.model),
                script=digest(__file__),warmup=4,images=len(names),summary=result,rows=rows)
    a.out.write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('cache','rows','config','model','out'):
        p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
