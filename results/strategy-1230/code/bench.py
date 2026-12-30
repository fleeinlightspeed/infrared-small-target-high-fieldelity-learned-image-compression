"""Measure frozen decoder throughput without updating a policy."""
import time,torch,os
from base import Model,now
from policy_data import partitions,train_images
from seq_reinforce import prepare
from search import luma

@torch.no_grad()
def run():
    model=Model('L')
    net=model.net
    db=train_images()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    data=[prepare(model,db,name) for name in partitions()['train'][:8]]
    h=torch.cat([x[-1] for x in data])
    q=torch.cat([x[0].q for x in data])
    print('input',h.shape,q.shape,flush=True)
    def compute(h,q):
        return luma(net.g_s(q+.5*net.tca(h,q)[2].tanh()).clamp(0,1))
    ref=compute(h,q)
    for mode in ['fp32','tf32','amp']:
        torch.backends.cuda.matmul.allow_tf32=mode=='tf32'
        torch.backends.cudnn.allow_tf32=mode=='tf32'
        with torch.autocast('cuda',enabled=mode=='amp',dtype=torch.float16):
            for k in (8,16,32,64):
                a=h.repeat(k//8,1,1,1);b=q.repeat(k//8,1,1,1)
                try:
                    out=compute(a,b)
                    err=(out[:8].float()-ref).abs()
                    torch.cuda.reset_peak_memory_stats()
                    t=now()
                    for _ in range(4): out=compute(a,b)
                    dt=(now()-t)/(4*k)
                    print(mode,k,'ms/image',round(1000*dt,4),'mem',round(torch.cuda.max_memory_allocated()/2**20),'mae/max',float(err.mean()),float(err.max()),flush=True)
                except Exception as e:
                    print('error',str(e)[:550])
                    break
if __name__=='__main__':run()
