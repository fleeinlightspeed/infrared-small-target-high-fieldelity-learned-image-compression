"""Measure agreement given true prefix states, only after all student weights are frozen."""
import argparse
import json
from pathlib import Path
import torch
from joint import from_checkpoint,action_id,unpack
from targets import prefix,scene_input
from labels import groups,digest
from train import batches
from train_bc import load_cache,prefix_arrays


def history_only(acts):
    """The v1 loader uses (-1, 0) for unused steps. Scatter needs a legal index."""
    padding = acts[:,:,0] == -1
    assert ((acts[:,:,1] == 0) == padding).all()
    return acts.masked_fill(padding[:,:,None], 0)


@torch.no_grad()
def check(model,data,acts,lens):
    acts=history_only(acts)
    ans=[]
    for rows,ix,t,caps in batches(lens,16,4):
        s=model.prepare(scene_input(data,rows))
        img=torch.as_tensor(rows)[ix].to(acts.device)
        before=torch.as_tensor(t,device=acts.device)
        q=prefix(s.q0[ix],acts[img],before)
        pred=model.predict(s,q,32,torch.tensor(ix,device=q.device))
        logits=pred.logits.flatten(1)
        choice=logits.topk(5,1).indices
        pos,sign=acts[img,before].unbind(1)
        ref=action_id(pos,sign)
        go=pred.stop<0
        top=unpack(choice[:,0])
        hit=go & choice[:,0].eq(ref)
        nll=torch.logsumexp(logits,1)-logits.gather(1,ref[:,None]).squeeze(1)
        nll+=torch.nn.functional.softplus(pred.stop)
        ans.append(torch.stack((hit,go & (choice==ref[:,None]).any(1),
                                go & (top.index%256==pos%256),go & (top.index//256==pos//256),
                                go & (top.delta==sign),before.eq(0),nll),1))
    v=torch.cat(ans).cpu()
    def counts(tensor):
        row=tensor.sum(0).tolist()
        return dict(count=len(tensor),exact=int(row[0]),top5=int(row[1]),cell=int(row[2]),
                    channel=int(row[3]),sign=int(row[4]),move_nll=row[6]/len(tensor))
    return dict(all=counts(v),first=counts(v[v[:,5].bool()]))


def run(a):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    names=groups()[a.group]
    data,ref=load_cache(a.cache,names,a.group,a.device)
    acts,lens,_=prefix_arrays(ref,a.device)
    res={}
    for item in a.weights:
        tag,path=item.split('=',1)
        net=from_checkpoint(path,a.device)
        res[tag]=dict(sha=digest(path),**check(net,data,acts,lens))
        print(tag,res[tag],flush=True)
    a.out.write_text(json.dumps(res,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--weights',nargs='+',required=True)
    p.add_argument('--group',choices=['hold','val'],required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
