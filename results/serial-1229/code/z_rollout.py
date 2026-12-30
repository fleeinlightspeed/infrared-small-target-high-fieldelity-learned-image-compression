"""Z-style, parent-by-parent, zero-synthesis deployment for the fitted policies.

Each parent supplies its own 144 prospects. Ranking and history use estimated
ROI distortion, estimated background and estimated rate. Teacher information
and true reconstructions cannot be read. Repeated positions are permitted.
"""
from pathlib import Path
import os,sys,argparse,json
import torch
from standalone import run_external,load_state,DEVICE
from dynamic_geometry import block_header,bit_count
from dynamic_spatial import predict,load_spatial
from reduced_proxy import load_proxy
from reduced_delta import load_delta
from template_world import convolutional_gradient
from impulse import pack_support,pad_support
from action_bank import propose,regions
from search import luma
from edit_world import begin,observe,weighted
from response_policy import ResponseActor,static_features,current_features
from train_response import digest
from block_data import init_jobs

DIRECT=128
SAVE=16
def price(dr):
    return .075*dr+.30*(dr+2).relu()+1.8*(dr-8).relu()
def table(net,scene,templates,state,err,var,masks,omit,left,base_bits):
    grad=convolutional_gradient(err,masks,templates[0])
    a=propose(net,state,grad,DIRECT,SAVE,omit)
    if omit.any():
        used=torch.zeros_like(omit)
        used.flatten()[a['ids'][:DIRECT][a['valid'][:DIRECT]]]=True
        saving=propose(net,state,grad,0,SAVE,used)
        a={k:torch.cat((v[:DIRECT],saving[k])) for k,v in a.items()}
    act={k:v[None] for k,v in a.items()}
    header=block_header(state.q,a['ids'],a['delta'])[None]
    support=pad_support([pack_support(err,masks)])
    tab=predict(support,act,header,templates,16,(luma(state.image)+err).clamp(0,255))
    initial=(masks*err[:,None].square()).sum((2,3))
    if var is not None:initial[:,3]=(err.square()+var).sum()
    bits=bit_count(net,state)
    tab.update(act,initial=initial,area=masks.sum((2,3)),base_rate=bits[:,None])
    obs=observe(tab,torch.arange(DIRECT+SAVE,device=state.q.device))
    spent=bits-base_bits
    start=begin(obs)._replace(spent=spent[:,None])
    x=current_features(obs,start,static_features(obs),left)[0,0]
    delta=start.change[0,0].T
    assert torch.isfinite(x).all()
    assert x.shape==(144,28)
    return a,x,delta,initial[0],spent,obs.rate[0]

def apply(parent,index,sign):
    q=parent.clone()
    q.flatten()[index]+=sign
    return q

def trial_order(pool):
    few=sorted(pool,key=lambda item:item[0])
    return few[:3]+[v for v in few if v[1]<=0][:4]+[v for v in few if v[1]<=-4][:4]+few[:16]

def deliver(scene,coder,pool,max_tries):
    seen=set()
    attempts=[]
    for _,dr,obj,parent,idx,sign,depth,on_path in trial_order(pool):
        if (obj,dr) in seen or len(seen)>=max_tries:continue
        seen.add((obj,dr))
        q=apply(parent,idx,sign)
        packet=coder.encode(q,scene.r)
        attempts.append(len(packet))
        if len(packet)<=len(scene.packet):
            return packet,q,dict(reason='accepted',tries=len(attempts),trial_sizes=attempts,
                                 chosen_depth=depth,on_path=on_path,estimated_obj=obj,estimated_rate=dr)
    return scene.packet,scene.state.q,dict(reason='bytes' if attempts else 'predicted_quality',
        tries=len(attempts),trial_sizes=attempts,chosen_depth=0,on_path=False)

def run(a):
    paths=init_jobs()[False]
    manifest=json.loads((Path(os.environ['C'])/'compact.json').read_text())
    r4=next(row for row in manifest if row['name']=='R4')
    inp=Path(a.predictor or paths['predictor'])
    if not a.predictor:assert digest(inp)==paths['sha256']
    delta=Path(paths['refiner'])
    assert digest(delta)==paths['refiner_sha256']
    for k in ('templates','world_weights'):
        assert digest(r4[k])==r4[k+'_sha256']
    templates=load_spatial(r4['templates'],r4['world_weights'],DEVICE)
    pred=load_proxy(inp,DEVICE)
    refine=load_delta(delta,DEVICE)
    actor=load_state(a.weights,ResponseActor()) if a.weights else None
    def rollout(model,coder,scene):
        net=model.net;s=scene.state;q=s.q
        masks=regions(s);lum=luma(s.image)
        base_bits=bit_count(net,s)
        omit=torch.zeros_like(q,dtype=torch.bool)
        stall=0;actions=[];visited=set();repeats=0
        calls=0;delta_calls=0;pool=[]
        if s.core.any():
            anchor=(q,scene.corr,pred(scene,templates[0]));calls+=1
            for step in range(a.steps):
                mu,sd,corr=net.tca(scene.h,q)
                state=s._replace(q=q,mu=mu,sigma=sd)
                is_base=q.equal(s.q)
                if is_base:
                    err,var=anchor[2],None
                elif a.full:
                    err,var=pred(scene._replace(state=state,corr=corr),templates[0]),None
                    calls+=1
                else:
                    err,var=refine(anchor,scene,lum,q,corr,templates)
                    delta_calls+=1
                action,x,change,now,spent,rate=table(net,scene,templates,state,err,var,masks,omit,
                                                    a.steps-step,base_bits)
                if step==0: baseline=now.clone()
                # Teacher-free approximation to the full historical candidate pool.
                diff=now[None]-baseline[None]+change
                obj=weighted(diff)+.002*diff[:,3]
                dr=spent+rate
                valid=action['valid']
                if actor is None:
                    previous=0. if is_base else price(spent)
                    rc=weighted(change)+.002*change[:,3]+price(dr)-previous
                    scores=rc.masked_fill(~valid,torch.inf)
                    j=int(scores.argmin()) if scores.min() < -1.e-4 else -1
                else:
                    j=int(actor(x[None],valid[None])[0].argmax())-1
                if j>=0:assert valid[j]
                choice=None
                for k,(o,r,ix,sign,ok) in enumerate(torch.stack((obj,dr,action['ids'].float(),
                                                   action['delta'].float(),valid.float()),1).tolist()):
                    if not ok:continue
                    if k==j:choice=(int(ix),int(sign))
                    if o<0 and r<=12 and (not a.path_only or k==j):
                        pool.append((o+.08*r,r,o,q,int(ix),int(sign),step+1,k==j))
                if j>=0:
                    ix,sign=choice
                    assert abs(sign)==1
                    actions.append([ix,sign])
                    repeats+=int(ix in visited);visited.add(ix)
                    q=apply(q,ix,sign)
                    stall=0;omit.zero_()
                else:
                    actions.append(None)
                    stall+=1
                    omit.flatten()[action['ids'][:DIRECT][valid[:DIRECT]]]=True
                    if stall>=3: break
        packet,out,stats=deliver(scene,coder,pool,a.tries)
        stats.update(passes=len(actions),decisions=len(actions),planned=sum(v is not None for v in actions),
                     repeat_moves=repeats,history_size=len(pool),joint_calls=delta_calls,proxy_calls=calls,
                     no_ops=actions.count(None),actions=actions)
        return packet,out,stats
    files=[__file__,inp,delta,r4['templates'],r4['world_weights']]
    if a.weights:files.append(a.weights)
    run_external(rollout,vars(a),a.split,files=files)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path)
    p.add_argument('--predictor',type=Path)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--tries',type=int,default=12)
    p.add_argument('--full',action='store_true')
    p.add_argument('--path-only',action='store_true')
    p.add_argument('--split',choices=['hold','val'],default='hold')
    args=p.parse_args()
    assert 1<=args.steps<=32 and 1<=args.tries<=12
    run(args)

