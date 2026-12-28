"""Training-only diagnostic of signals already present in the G32 teacher.

Measure agreement on validation or training labels, never during deployment.
"""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from markov import HERE
from labels import digest
from states import prefix


def stats(x,y):
    x,y=x.double(),y.double()
    return dict(cos=float(F.cosine_similarity(x,y,dim=0)),
                rms_x=float(x.square().mean().sqrt()),rms_y=float(y.square().mean().sqrt()))


@torch.no_grad()
def main(a):
    torch.set_num_threads(2)
    device=a.device
    rec=torch.load(a.maps,map_location=device,weights_only=True)
    maps=rec['mean'][:,None]
    assert maps.shape==(320,1,64,64)
    print('map',maps.amin().item(),maps.amax().item(),maps.std().item(),flush=True)
    def tokens(x):
        return F.conv_transpose2d(x,maps,stride=16,padding=24)
    def back(e):
        return F.conv2d(e,maps,stride=16,padding=24)
    all_data=[]
    for path in sorted((a.visited/a.group).glob('*.pt'))[:a.count]:
        item=torch.load(path,map_location=device,weights_only=True)
        assert item['times'][0]==0
        cached=torch.load(a.cache/a.group/path.name,map_location=device,weights_only=True)
        y=cached['y'][None]
        x,roi=cached['image'][None].float()/255.,cached['roi'][None].float()
        q0=y.round()
        t=torch.tensor(item['times'],device=device)
        n=len(t)
        if n<2:
            continue
        path=torch.tensor(item['path'],device=device)[None].expand(n,-1,-1)
        q=prefix(q0.expand(n,-1,-1,-1),path,t)
        grad=item['grad'].float()
        halo=F.max_pool2d(roi,3,1,1)
        live=halo.bool().expand(n,-1,-1,-1)
        w=.8*roi+.18*halo
        e=torch.zeros_like(live,dtype=torch.float32)
        e[live]=item['error'].flatten()
        est=tokens(q-y)
        high=255.*(x[:,:1]-F.avg_pool2d(x[:,:1],5,1,2))
        true=2*back(w*e)
        guess=2*back(w*est)
        step=2*back(w*(est-est[:1]))
        features=dict(e=e[:1][live[:1]],est=est[:1][live[:1]],high=high[live[:1]],
                      step=(est-est[:1])[live],err=(e-e[:1])[live],
                      estg=guess[0].flatten(),grad=grad[0].flatten(),limit=true[0].flatten(),
                      gdiff=(grad-grad[:1]).flatten(),gstep=step.flatten())
        all_data.append(features)
    data={k:torch.cat([d[k] for d in all_data]) for k in all_data[0]}
    result={'images':len(all_data)}
    for x,y in [('est','e'),('high','e'),('step','err'),('estg','grad'),
                ('limit','grad'),('gstep','gdiff')]:
        result[x+'_'+y]=stats(data[x],data[y])
    print(result,flush=True)
    a.out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('cache','visited','maps','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--group',choices=('fit','val'),default='fit')
    p.add_argument('--device',default='cuda')
    main(p.parse_args())
