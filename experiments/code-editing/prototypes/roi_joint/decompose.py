"""Post-hoc set comparison, not part of the student or any deployment decisions.

Run after T2 has been evaluated. Split its signed actions by overlap with G32.
Use the fixed integer latent and the frozen codec to measure both subsets.
"""
import argparse
import json
import math
from pathlib import Path
import torch
from joint import V1
from labels import digest,groups
from eval_frames import choices
from base import DEVICE,Model,sha,now
from pack import Coder
from policy_data import train_labels, label
from policy_metrics import score, check_frame


def split(student, teacher):
    proposed=set(map(tuple,student))
    expert=set(map(tuple,teacher))
    assert len(proposed)==len(student) and len(expert)==len(teacher)
    return dict(L=set(), Student=proposed, G32=expert, Both=proposed&expert,
                StudentOnly=proposed-expert, TeacherOnly=expert-proposed)


@torch.no_grad()
def run(a):
    ref=json.loads((a.cache/'labels.json').read_text())
    trials={r['name']:r for r in json.loads(a.rows.read_text()) if r['method']==a.student}
    want=groups()['hold']
    assert set(trials)==set(want)
    model=Model('L')
    coder=Coder(model)
    masks=train_labels(a.masks)
    a.out.mkdir(exist_ok=True,parents=True)
    details=[]
    start=now()
    for i,name in enumerate(want):
        base=ref[name]
        p=a.cache/'hold'/Path(name).with_suffix('.pt')
        assert base['cache_sha']==digest(p) and base['group']=='hold'
        raw=torch.load(p,map_location='cpu',weights_only=True)
        d={key:value[None].to(DEVICE) for key,value in raw.items()}
        q0=d['y'].round().contiguous()
        z=d['hyper']
        x=d['image'].float()/255.
        trial=trials[name]
        sets=split(trial['action_list'],base['moves'])
        expected=dict(L=base['original_sha'],G32=base['teacher_sha'],Student=trial['trial_sha'])
        made={}
        for method,moves in sets.items():
            q=q0.clone()
            for k,s in moves:
                assert 0<=k<q.numel() and abs(s)==1
                q.view(-1)[k]+=s
            assert int(q.ne(q0).sum())==len(moves)
            packet=coder.encode(q,z)
            if method in expected:
                assert sha(packet)==expected[method]
            made[method]=(packet,q)
        gt=label(masks,name)
        core=torch.nn.functional.max_pool2d(d['roi'].float(),16,16).flatten().cpu().tolist()
        for method,(packet,q) in made.items():
            rec=check_frame(coder,packet,q,z)
            row=score(name,method,x,d['roi'],gt,packet,rec,len(sets[method]))
            if method=='Student':
                assert abs(row['sse']-trial['trial_sse'])<1e-5
            row['core_moves']=sum(int(core[k%256])
                                  for k,s in sets[method])
            for measure,mask in (
                    ('to_zero',q.eq(0)),('from_zero',q0.eq(0)),('toward_zero',q.abs()<q0.abs()),
                    ('round_direction',(d['y']-q0)*(q-q0)>0)):
                row[measure]=int((q.ne(q0)&mask).sum())
            details.append(row)
        if (i+1)%16==0:
            print(i+1,len(want),round(now()-start,2),flush=True)
    baseline={r['name']:r for r in details if r['method']=='L'}
    summary={}
    for tag in sets:
        samples=[r for r in details if r['method']==tag]
        safe=[r if r['size']<=baseline[r['name']]['size'] else baseline[r['name']] for r in samples]
        def gain(rows):
            return 10*math.log10(sum(r['sse'] for r in baseline.values())/sum(r['sse'] for r in rows))
        counts={k:sum(r[k] for r in samples) for k in
                ('edits','core_moves','to_zero','from_zero','toward_zero','round_direction')}
        row=dict(**counts,trial_db=gain(samples),guarded_db=gain(safe),
                 delta_bytes=sum(r['size']-baseline[r['name']]['size'] for r in samples),
                 fallback=sum(r['size']>baseline[r['name']]['size'] for r in samples))
        print(tag,row,flush=True)
        summary[tag]=row
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
    (a.out/'rows.json').write_text(json.dumps(details,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--rows',type=Path,required=True)
    p.add_argument('--student',default='T2_32')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    run(p.parse_args())
