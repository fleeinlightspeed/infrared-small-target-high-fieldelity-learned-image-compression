"""Synthetic, CPU-only tests. No project images or trained model required."""
import copy, json
from types import SimpleNamespace
import numpy as np
import torch
from dynamic_policy import DynamicActor,initial_input,readout,signals
from dynamic_train import collect,Trajectories
from dynamic_graph import unpack,padded
from response_train import Reward,terminal_cost
from action_bank import quadratic
from edit_world import begin,advance
from train_direct import inputs
from contexts import synth,energies
from real_reward import RealReward
from full_policy import FullActor,full_block,update_full,sample,combine
from response_policy import valid_moves,static_features
from fit_cached import sig

class Toy(torch.nn.Module):
    def tca(self,h,q):
        return h,h,(q+h)*.2
    def g_s(self,z):
        # Nonlinear neighbour interaction ensures joint and additive SSE can differ.
        return torch.sigmoid(.03*(z+z.roll(1,-1)+z.roll(1,-1)*z)).expand(-1,3,-1,-1)
def fixture():
    torch.manual_seed(41)
    B=2
    e=RealReward.__new__(RealReward)
    e.net=Toy().eval()
    e.device='cpu'
    e.ids=torch.stack([torch.randperm(144) for i in range(B)])
    e.delta=torch.randint(2,(B,144)).float()*2-1
    e.valid=torch.ones_like(e.ids,dtype=torch.bool)
    e.memo=[{} for _ in range(B)]
    e.onehot=np.packbits(np.concatenate([np.zeros((1,144),np.uint8),np.eye(144,dtype=np.uint8)]),axis=1)
    e.chunk=7
    q=torch.randint(-2,3,(B,1,12,12)).float()
    h=torch.randn_like(q)
    x=synth(e.net,h,q)+torch.randn(B,12,12)*2
    masks=torch.rand(B,5,12,12)>.65
    masks[:,3]=True
    e.data=dict(q=q,h=h,x=x,masks=masks)
    feature=torch.randn(B,144,11)
    feature[...,10]=0;feature[:,128:,10]=1
    info=dict(ids=e.ids,valid=e.valid,delta=e.delta,area=masks[:,:4].sum((2,3)),base_rate=torch.zeros(B,1),
              feature=feature,rate=torch.randn(B,144)*.6)
    info["est_rate"]=info["rate"]
    fields=[]
    for b in range(B):
        y=synth(e.net,h[b:b+1],q[b:b+1])
        changes=torch.zeros(144,144).scatter_(1,e.ids[b,:,None],e.delta[b,:,None]).view(-1,1,12,12)
        effect=synth(e.net,h[b:b+1],q[b:b+1]+changes)-y
        fields.append(quadratic(y-x[b],effect,masks[b:b+1]))
    for k in fields[0]:
        a=torch.stack([v[k] for v in fields])
        info[k]=info['est_'+k]=a[:,:4]
        info['gt_'+k]=a[:,4:]
    return e,info
def sequential(e,choices,gt,obs,objective):
    T,B,G=choices.shape
    q=e.data['q'][:,None].repeat(1,G,1,1,1)
    old=torch.zeros(B,G)
    edits=torch.zeros_like(old)
    hist=[]
    for j,ch in enumerate(choices):
        total=torch.zeros(B,G,5)
        for i in range(B):
            for g in range(G):
                k=int(ch[i,g])-1
                if k>=0:
                    q[i,g].flatten()[obs.ids[i,k]]+=obs.delta[i,k]
                    edits[i,g]+=1
                y=synth(e.net,e.data['h'][i:i+1],q[i,g:g+1])
                total[i,g]=energies(y,e.data['x'][i:i+1],e.data['masks'][i:i+1])
        if j==0:state=begin(obs,G)
        state=advance(obs,state,ch)._replace(error=total[:,:,:4])
        val,fail=objective.potential(obs,state,gt,total[:,:,4:],edits)
        hist.append((val-old)*ch.ne(0))
        old=val
    return terminal_cost(torch.stack(hist),choices,fail)

def main():
    torch.set_num_threads(1)
    e,data=fixture()
    actor=FullActor()
    fixed=DynamicActor()
    fixed.load_state_dict(actor.state_dict())
    r=Reward(linear_mix=1.)
    checked=0
    for direct in [64,128]:
        obs,gt,real=inputs(data,direct)
        # STOP-only, repeated sets in different orders, last saving column, last-edit risk.
        ch=torch.tensor([[[0,1,2,direct+16],[0,1,2,direct+16]],
                         [[0,2,1,1],[0,2,1,1]],[[0,0,3,2],[0,0,3,2]],[[0,0,0,0],[0,0,4,0]]])
        batch=Trajectories(None,None,torch.cat([torch.ones_like(ch[:1]),ch[:-1]],0).ne(0),ch,None,ch.float()*0)
        scored,diag=e.score(batch,[0,1],gt,real,r,direct,True)
        exact=sequential(e,ch,gt,real,r)
        torch.testing.assert_close(scored.rewards,exact)
        b,info=e.score(batch,[0,1],gt,real,r,direct)
        assert info['unique_new']==0 and torch.equal(b.rewards,exact)
        checked+=int(ch.ne(0).sum())
        before=begin(obs)
        x0,m0=initial_input(obs,8)
        f=fixed(x0,m0)
        fresh=actor(x0,m0,f.origin)
        assert torch.allclose(fresh,readout(f,signals(obs,before,8),m0[:,None])[:,0])
        assert torch.equal(fresh.argmax(-1),full_block(actor,obs,8,0.)[0][0,:,0])
    obs,gt,real=inputs(data,128)
    for mod in actor.slope,actor.stop_slope:
        torch.nn.init.zeros_(mod.weight);torch.nn.init.zeros_(mod.bias)
    fixed.load_state_dict(actor.state_dict())
    torch.manual_seed(9)
    b=sample(actor,obs,gt,r,8,8,real)
    torch.manual_seed(9)
    baseline=collect(fixed,obs,gt,r,8,8,real)
    assert torch.equal(b.choice[0],baseline.choice[0])
    # A zero-slope current-state full actor can already differ at subsequent decisions.
    assert not torch.equal(b.old_logp[1:],baseline.old_logp[1:])
    state=begin(obs,8)
    static=static_features(obs)[:,None]
    origin=signals(obs,state,8)
    for j in range(8):
        feat=signals(obs,state,8-j)
        ok=valid_moves(obs,state,8-j)
        scores=actor(combine(static,feat),ok,origin)
        lp=scores.log_softmax(-1).gather(-1,b.choice[j,...,None]).squeeze(-1)
        torch.testing.assert_close(lp,b.old_logp[j])
        state=advance(obs,state,b.choice[j])
    clone=copy.deepcopy(actor)
    for a,c in [(actor,3),(clone,8)]:
        opt=torch.optim.AdamW(a.parameters(),lr=.00025,weight_decay=.01)
        update_full(a,opt,obs,b,torch.ones(2),chunk=c,verify=True)
    for p,q in zip(actor.parameters(),clone.parameters()):
        torch.testing.assert_close(p,q,atol=5.e-6,rtol=1.e-5)
    torch.manual_seed(1729)
    network=FullActor()
    for mod in network.slope,network.stop_slope:
        torch.nn.init.zeros_(mod.weight);torch.nn.init.zeros_(mod.bias)
    assert sig(network)=='c8d6582d3558918276f8173292880f73f6e3385a3b111aff9cd372797bef1320'
    print(json.dumps(dict(cumulative_edits_checked=checked,cache=True,stop=True,risk=True,step_logp=True,
           nonzero_grads=True,chunked_backward=True,n48=sum(p.numel() for p in network.parameters()),
           n96=sum(p.numel() for p in DynamicActor(96).parameters()),initial_tensor=sig(network)),indent=1))
if __name__=='__main__':main()
