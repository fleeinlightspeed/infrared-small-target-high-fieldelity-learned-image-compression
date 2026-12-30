"""Replay held-out decisions after encoding. Extra measurements cannot affect selected files."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from unittest.mock import patch

import torch

from action_bank import regions
from base import DEVICE, Model, sha
from dynamic_codec import make_scene, load_manifest
from dynamic_graph import enable
from edit_world import weighted
from pack import Coder
from policy_data import partitions, train_images
from reduced_proxy import load_proxy
from search import luma
import reduced_dynamic as rd


def audit_selection(model,coder,scene,policy,job,predictor,refiner=None):
    # The unmodified methods and tensors are used for every decision. The tap
    # records arguments and results but never calls the decoder or changes inputs.
    blocks = []
    history = []
    proposal,one_block = rd.proposal,rd.one_block
    def observe(net,s,masks,err,*a,**kw):
        result = proposal(net,s,masks,err,*a,**kw)
        blocks.append((s.q,err,result[0]))
        return result
    def record(*a,**kw):
        sequence,calls = one_block(*a,**kw)
        history.append(sequence)
        return sequence,calls
    visits = []
    with patch.object(rd,'proposal',observe),patch.object(rd,'one_block',record):
        packet,final,stats = rd.correct_reduced(model.net,coder,scene,*policy,
                        mode=job['mode'],refresh=job.get('refresh',()),predictor=predictor,
                        refiner=refiner,skip_below=job.get('skip_below'),log=visits)
    assert len(blocks)==len(history)==stats['passes']
    return packet,final,stats,blocks,history,visits


def measure(net,scene,q):
    _,_,corr = net.tca(scene.h,q)
    return luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))-luma(scene.state.image)


def write(path,records):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,list(records[0]))
        w.writeheader()
        w.writerows(records)


@torch.no_grad()
def run(a):
    db = train_images()
    names = partitions()['train'][583:]
    assert len(names)==64
    jobs = [j for j in json.loads(a.suite.read_text()) if j['name'] in a.methods]
    assert len(jobs)==len(a.methods) and all(j['policy']=='R4' for j in jobs)
    refs = {}
    for p in a.reference:
        assert json.loads((p/'config.json').read_text())['split']=='hold'
        for r in json.loads((p/'rows.json').read_text()):
            key = r['method'],r['name']
            if key in refs:
                assert refs[key]==r['sha']
            refs[key] = r['sha']
    model = Model('L')
    coder = Coder(model)
    policy = enable(load_manifest(a.config,Path.cwd(),method='R4')['R4'])
    predictors = {}
    refiners = {}
    for job in jobs:
        if 'refiner' in job:
            from reduced_delta import load_delta
            file = Path(job['refiner'])
            assert sha(file.read_bytes())==job['refiner_sha256']
            refiners[job['name']] = load_delta(file,DEVICE)
        if 'predictor' in job:
            file = Path(job['predictor'])
            assert sha(file.read_bytes())==job['sha256']
            predictors[job['name']] = load_proxy(file,DEVICE)
    a.out.mkdir(exist_ok=False,parents=True)
    actions,rounds = [],[]
    checks = 0
    for idx,name in enumerate(names):
        x,c,b = db.read([name])
        scene = make_scene(model,coder,x,c,b)
        masks = regions(scene.state)
        def energy(e):
            return float(weighted((masks*e[:,None].square()).sum((0,2,3))))
        results = []
        for job in jobs:
            k = job['name']
            result = audit_selection(model,coder,scene,policy,job,predictors.get(k),refiners.get(k))
            assert sha(result[0])==refs[k,name], (name,k)
            checks += 1
            results.append((k,result))
        # Every packet is already finalized and compared with an earlier run.
        baseline = measure(model.net,scene,scene.state.q)
        initial = energy(baseline)
        for k,(_,final,stats,blocks,sequences,visits) in results:
            before = scene.state.q
            count = 0
            real = baseline
            for i,((q,estimate,obs),trace) in enumerate(zip(blocks,sequences)):
                assert q.equal(before)
                e0 = energy(real)
                divergence = energy(real-estimate)
                delta = visits[i]['edits']-count if i<len(visits) else 0
                after = q.contiguous().clone()
                for t in range(delta):
                    j = int(trace[t].choice[0,0])-1
                    assert j>=0
                    pos = int(obs.ids[0,j])
                    sign = int(obs.delta[0,j])
                    assert abs(sign)==1
                    after.view(-1)[pos] += sign
                    actions.append(dict(image=name,method=k,block=i+1,action=count+t+1,
                                 index=pos,channel=pos//256,y=pos//16%16,x=pos%16,sign=sign,
                                 in_sent_file=int(final.flatten()[pos]!=scene.state.q.flatten()[pos])))
                count += delta
                actual = measure(model.net,scene,after) if delta else real
                e1 = energy(actual)
                pred = visits[i]['predicted_sse'] if delta else energy(estimate)
                rounds.append(dict(image=name,method=k,block=i+1,actions=delta,
                               original_sse=initial,start_sse=e0,observation_error_sse=divergence,
                               end_sse=e1,predicted_end_sse=pred,end_abs_error=abs(e1-pred),
                               worse=int(e1>e0),sent_edits=int(final.ne(scene.state.q).sum()),
                               decision_syntheses=stats['reconstructions'],reason=stats['reason']))
                real,before = actual,after
            assert count==int(before.ne(scene.state.q).sum())
        if (idx+1)%8==0:
            print(idx+1,checks,flush=True)
    write(a.out/'actions.csv',actions)
    write(a.out/'rounds.csv',rounds)
    groups = defaultdict(list)
    for row in rounds:
        groups[row['method'],row['block']].append(row)
    summary = []
    for (k,block),g in groups.items():
        def total(field):
            return sum(row[field] for row in g)
        summary.append(dict(method=k,block=block,images=len(g),moves=total('actions'),
                     observation_error_over_L=total('observation_error_sse')/total('original_sse'),
                     end_abs_error_over_L=total('end_abs_error')/total('original_sse'),
                     worsened=total('worse'),energy_after_over_L=total('end_sse')/total('original_sse')))
    write(a.out/'summary.csv',summary)
    (a.out/'verification.json').write_text(json.dumps(dict(packet_matches=checks,split='hold',
                  methods=a.methods,source=sha(Path(__file__).read_bytes())),indent=2))
    print('Verified',checks,'packets',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('out','suite','config'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--methods',nargs='+',default=['R4_initial','R4_initial_2','R4_initial_13',
                                                   'R4_endpoints_2','R4_proxy'])
    p.add_argument('--reference',type=Path,nargs='+',required=True)
    run(p.parse_args())
