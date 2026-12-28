"""Single-image latency of the frozen primary encoder. No decoder, teacher or GT."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from eval_frames import choices, Model, Coder, ROIPolicy, DEVICE, sha, groups, train_images
from labels import digest


def stats(values):
    return dict(mean_ms=1000*statistics.mean(values), median_ms=1000*statistics.median(values),
                p90_ms=1000*float(np.quantile(values,.9)))


@torch.no_grad()
def run(a):
    db = train_images()
    names = groups()['hold']
    reference = {(r['name'],r['method']):r for r in json.loads(a.rows.read_text())}
    net = ROIPolicy().to(DEVICE).eval().requires_grad_(False)
    net.load_state_dict(torch.load(a.weights, map_location=DEVICE, weights_only=True))
    codec = Model('L')
    coder = Coder(codec)
    budgets = [1,4,8,16,32]
    calls = []
    seen = []
    hook = codec.net.g_s.register_forward_pre_hook(lambda *args:calls.append(1))
    try:
        for i,name in enumerate(names[:4]+names):
            # Cyclic order reduces fixed-position timing bias across the five budgets.
            shift = i%len(budgets)
            order = budgets[shift:]+budgets[:shift]
            variants = {'BC_'+str(n):(net,n) for n in order}
            data = db.read([name])
            done, _ = choices(codec,coder,*data,variants)
            for key,(packet,q,info) in done.items():
                recorded = reference[name,key]
                assert sha(packet)==recorded['sha']
                assert info['action_list']==recorded['action_list']
                assert info.get('trial_sha',None)==recorded.get('trial_sha',None)
                if i>=4:
                    seen.append(dict(name=name,method=key,sha=sha(packet),seconds=info['seconds'],
                                     rollout=info['rollout'],attempted=info['attempted']))
            if (i+1)%16==0:
                print('frames',i+1,flush=True)
        assert not calls
    finally:
        hook.remove()
    report = dict(warmup=4,images=len(names),workload='single-image, MSHNet predictions cached',
                  device=torch.cuda.get_device_name() if DEVICE=='cuda' else DEVICE,
                  sha256=digest(a.weights),rows_sha=digest(a.rows),script_sha=digest(__file__),
                  synthesis_calls=len(calls),variants={},records=seen)
    for key in ['L']+['BC_'+str(n) for n in budgets]:
        subset = [r for r in seen if r['method']==key]
        assert [r['name'] for r in subset]==names
        total = stats([r['seconds'] for r in subset])
        policy = stats([r['rollout'] for r in subset])
        report['variants'][key] = dict(including_base=total,policy=policy)
        print(key, round(total['mean_ms'],2),round(policy['mean_ms'],2), flush=True)
    a.out.write_text(json.dumps(report,allow_nan=False,indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--rows',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
