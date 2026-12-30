"""Separate CUDA stream intervals of synthesis, context and estimates on 16 development inputs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import torch

from base import DEVICE, Model, sha
from dynamic_codec import load_manifest
from dynamic_graph import enable
from eval_reduced_dynamic import encode
from pack import Coder
from policy_data import partitions,train_images
from reduced_delta import load_delta
from reduced_proxy import load_proxy


class Intervals:
    def __init__(self):
        self.records = []
        self.opened = {}

    def start(self,kind):
        assert not self.opened
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.opened[kind] = event

    def stop(self,kind):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.records.append((kind,self.opened.pop(kind),end))

    def wrap(self,kind,fn):
        def measured(*args):
            self.start(kind)
            out = fn(*args)
            self.stop(kind)
            return out
        return measured

    def attach(self,kind,module):
        return [module.register_forward_pre_hook(lambda *_:self.start(kind)),
                module.register_forward_hook(lambda *_:self.stop(kind))]

    def read(self):
        assert not self.opened
        row = {}
        torch.cuda.synchronize()
        for kind in ('gs','tca','proxy','delta'):
            durations = [s.elapsed_time(e) for k,s,e in self.records if k==kind]
            row[kind+'_calls'] = len(durations)
            row[kind+'_ms'] = sum(durations)
        self.records.clear()
        return row


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def run(a):
    names = partitions()['val']
    assert len(names)==16 and DEVICE=='cuda'
    db = train_images()
    model = Model('L')
    coder = Coder(model)
    entries = json.loads(a.config.read_text())
    for k in ('weights_sha256','templates_sha256','world_weights_sha256'):
        assert len({r[k] for r in entries})==1
    policies = load_manifest(a.config,Path.cwd())
    actor,_,templates = enable(policies['R4'])
    policies = {k:(actor,opts,templates) for k,(_,opts,_) in policies.items()}
    expected = {}
    for path in a.refs:
        assert json.loads((path/'config.json').read_text())['split']=='val'
        for r in json.loads((path/'rows.json').read_text()):
            expected[r['method'],r['name']] = r['sha']
    jobs = {}
    for suite in a.suites:
        for job in json.loads(suite.read_text()):
            jobs[job['name']] = job
    jobs = [jobs[k] for k in a.methods]
    assert len({j['name'] for j in jobs})==len(jobs)
    assert {'S24','R2','R4'}<={j['name'] for j in jobs}
    meter = Intervals()
    functions = {}
    for job in jobs:
        for fk,hk,load,kind in [('predictor','sha256',load_proxy,'proxy'),
                               ('refiner','refiner_sha256',load_delta,'delta')]:
            if fk in job:
                path = Path(job[fk])
                assert sha(path.read_bytes())==job[hk]
                if str(path) not in functions:
                    functions[str(path)] = meter.wrap(kind,load(path,DEVICE))
    a.out.mkdir(exist_ok=False,parents=True)
    encode(model,coder,policies,*db.read(names[:1]),0,jobs,functions,True)
    meter.read()
    handles = meter.attach('gs',model.net.g_s)+meter.attach('tca',model.net.tca)
    rows = []
    try:
        for i,name in enumerate(names):
            inputs = db.read([name])
            j = i%len(jobs)
            for job in jobs[j:]+jobs[:j]:
                k = job['name']
                # No setup is shared between methods in this timing run.
                out,_ = encode(model,coder,policies,*inputs,0,[job],functions,True)
                frame,_,info = out[k]
                parts = meter.read()
                assert parts['gs_calls']==info['reconstructions']
                total = info['seconds']*1000
                rest = total-sum(t for k2,t in parts.items() if k2.endswith('_ms'))
                has_reference = (k,name) in expected
                matched = int(sha(frame)==expected[k,name]) if has_reference else None
                rows.append(dict(name=name,method=k,ms=total,**parts,other_ms=rest,
                                 reference_match=matched,sha=sha(frame)))
            print(i+1,len(rows),flush=True)
    finally:
        for handle in handles:
            handle.remove()
    write(a.out/'intervals.csv',rows)
    summary = []
    for job in jobs:
        group = [r for r in rows if r['method']==job['name']]
        dur = {key:mean(r[key] for r in group) for key in group[0] if key.endswith(('_ms','_calls')) or key=='ms'}
        matches = sum(r['reference_match']==1 for r in group)
        missing = sum(r['reference_match'] is None for r in group)
        summary.append(dict(method=job['name'],images=len(group),**dur,
                            gs_share=dur['gs_ms']/dur['ms'],matching=matches,missing=missing))
    write(a.out/'summary.csv',summary)
    meta = dict(split='val',names=names,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                source=sha(Path(__file__).read_bytes()),methods=jobs)
    (a.out/'settings.json').write_text(json.dumps(meta,indent=2))
    print('Reference matches',sum(r['matching'] for r in summary),'of',len(rows),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--suites',required=True,type=Path,nargs='+')
    p.add_argument('--refs',required=True,type=Path,nargs='+')
    p.add_argument('--methods',nargs='+',default=[
        'S24','S24_prune','S24_joint_endpoints_select','R2','R2_joint_endpoints_1_select',
        'R4','R4_endpoints_13','R4_joint_endpoints_13','R4_joint_endpoints_13_select',
        'Route25','RouteAll','R2_proxy_joint','R4_latent_joint'])
    run(p.parse_args())
