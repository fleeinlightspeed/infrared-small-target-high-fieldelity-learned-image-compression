"""CPU-only demonstration on the encoder cache for a single image.

The cache is an input to this reproducibility example. It is never sent.
The routine deliberately has no codec decoder, quality metric or labels.
"""
import argparse
from pathlib import Path
import torch
from inference28 import load_policy,Inputs
from halt import features
from markov import unpack


@torch.no_grad()
def trace(weights,cache,cap=32):
    if not 0<=cap<=32:
        raise ValueError('Maximum edits must be in [0,32].')
    torch.set_num_threads(2)
    model=load_policy(weights)
    x=torch.load(cache,weights_only=True,map_location='cpu')
    y,roi,mu,sigma=(x[k][None] for k in ('y','roi','mu','sigma'))
    # The aligned architecture does not read raw image values.
    inp=Inputs(torch.empty(0),roi,y,y.round(),mu,sigma)
    scene=model.prepare(inp)
    q=scene.q0
    rows=[]
    for t in range(cap):
        raw,embedding=model.base.predict_state(scene,q,cap)
        extra=model.head(features(scene,q,cap,raw,embedding))
        record=dict(step=t+1,base=float(raw.stop),head=float(extra))
        if not scene.local.any() or raw.stop>=0 or extra>=0:
            rows.append(dict(record,action='stop'))
            break
        idx=raw.logits.flatten(1).argmax(1)
        ix,d=unpack(idx)
        c,pos=divmod(int(ix),256)
        row,col=divmod(pos,16)
        old=int(q[0,c,row,col])
        assert old==int(scene.q0[0,c,row,col])
        q=q.clone()
        q[0,c,row,col]+=int(d)
        rows.append(dict(record,action='edit',channel=c,row=row,col=col,
                         old=old,change=int(d),new=int(q[0,c,row,col])))
    final,_=model.rollout(inp,cap)
    assert q.equal(final)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--cap',type=int,default=32)
    a=p.parse_args()
    rows=trace(a.weights,a.cache,a.cap)
    print('步数   通道   行   列   修改前   修改后   基础停止分   额外停止分')
    for r in rows:
        s='{step:4}   '.format(**r)
        s+=('{channel:4}  {row:3}  {col:3}   {old:5}    {new:5}'.format(**r)
            if r['action']=='edit' else '停止'.ljust(26))
        print(s+'    {base:8.3f}    {head:8.3f}'.format(**r))
    print('尝试修改',sum(r['action']=='edit' for r in rows),'次。实际发送还取决于试编码字节数。')
