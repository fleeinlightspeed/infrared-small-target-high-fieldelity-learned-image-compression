"""Measure the network alone on real frozen Z features. Exclude preparation and transfer."""
import json,os,sys,hashlib,time
from pathlib import Path
import numpy as np
import torch
from response_policy import ResponseActor

@torch.no_grad()
def bench(folder,weights,out):
    model=ResponseActor().to('cuda').eval()
    model.load_state_dict(torch.load(weights,weights_only=True,map_location='cuda'))
    s=torch.load(folder,weights_only=True,map_location='cpu')
    data=[(r['x'][None].to('cuda'),r['valid'][None].to('cuda')) for r in s['rows']]
    assert len(data)==16
    def one():
        return [model(x,valid).argmax(-1) for x,valid in data+data]
    for _ in range(12):one()
    gpu=[];wall=[]
    t0,t1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    for _ in range(150):
        torch.cuda.synchronize()
        start=time.perf_counter()
        t0.record()
        actions=one()
        t1.record()
        t1.synchronize()
        wall.append(1000*(time.perf_counter()-start))
        gpu.append(t0.elapsed_time(t1))
    assert len(actions)==32
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    v=dict(warmups=12,n=150,forwards=32,inputs_sha=sha(folder),weights_sha=sha(weights),
           gpu_name=torch.cuda.get_device_name(),wall_ms=wall,gpu_ms=gpu,
           wall_mean_ms=np.mean(wall),gpu_mean_ms=np.mean(gpu),
           wall_median_ms=np.median(wall),wall_p90_ms=np.quantile(wall,.9),
           actions=torch.cat(actions).tolist(),parameters=sum(p.numel() for p in model.parameters()))
    (out/'latency.json').write_text(json.dumps(v,indent=1))
    print('32 forwards+argmax','wall ms',v['wall_median_ms'],'p90',v['wall_p90_ms'],'CUDA ms',v['gpu_mean_ms'])
if __name__=='__main__':bench(Path(sys.argv[1]),Path(sys.argv[2]),Path(os.environ['O']))
