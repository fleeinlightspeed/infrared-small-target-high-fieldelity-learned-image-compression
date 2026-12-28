"""CPU regression tests. No checkpoint, remote access or training required."""
from pathlib import Path
from types import SimpleNamespace
import unittest
import random
import torch

from shared28 import CAP,fix_precision
from protocol28 import DEMO,EXTRA,QUERY,PER_EPOCH,ARCH,POLICY
from actor28 import exposure
from visits28 import sample_decisions,force32
from sample28 import plan,matching_labels
from markov import build,action_id,unpack,Inputs
from targets import prefix
from process28 import Terms,relative,decision_logprob,clipped_objective


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        fix_precision()

    def test_paired_sampling(self):
        paths={str(k):[[x,1] for x in range(32)] for k in range(563)}
        stops={n:int(n)%33 for n in paths}
        for arm,ignore in [('C',563),('M',282),('N',0)]:
            a=plan(arm,paths,stops,20101)
            self.assertEqual(a,plan(arm,paths,stops,20101))
            self.assertEqual(len(a['ignore']),ignore)
            self.assertEqual(sum(map(len,a['times'].values())),QUERY)
            for n,ts in a['times'].items():
                self.assertEqual(ts,sorted(set(ts)))
                self.assertTrue(all(0<=t<=len(a['paths'][n]) and t<32 for t in ts))
                self.assertEqual(len(a['paths'][n]),32 if n in a['ignore'] else stops[n])
            if arm=='C':
                self.assertEqual(a['times'],sample_decisions(paths,20101)[0])
        zero=plan('N',paths,{n:0 for n in paths},20101)
        self.assertEqual(zero['visited'],563)
        self.assertTrue(all(t==[0] for t in zero['times'].values()))

    def test_exposure_and_replacement_only_if_needed(self):
        for n in (563,2711,3603,21618):
            slots=[list(range(i,DEMO+n,563)) for i in range(563)]
            pick,visits=exposure(slots,400)
            flat=sorted(v for chunk in pick for v in chunk)
            self.assertEqual(flat,list(range(DEMO))+sorted(visits))
            self.assertEqual(len(visits),EXTRA)
            self.assertEqual(len(flat),5*EXTRA)
            self.assertEqual(len(set(visits)),min(n,EXTRA))
            self.assertTrue(all(v%563==i for i,seq in enumerate(pick) for v in seq))

    def test_cache_is_state_specific(self):
        fields={k:torch.arange(3) for k in ('ids','logits','stop_logit','stop')}
        data=[{'a':dict(times=[0,1,2],path=[[10,1],[11,-1]],check=True,**fields)}]
        x=matching_labels(data,'a',[[11,-1],[10,1]])
        self.assertEqual(set(x),{0,2})
        y=matching_labels(data,'a',[[10,1],[11,1]])
        self.assertEqual(set(y),{0,1})

    def test_grid_roundtrip(self):
        x=torch.arange(320*256*2)
        moves=unpack(x)
        self.assertTrue(torch.equal(action_id(*moves),x))
        self.assertTrue((moves.delta.abs()==1).all())

    def test_prefix_and_padding(self):
        q=torch.zeros(3,1,1,6)
        paths=torch.tensor([[[1,1],[0,-1],[-1,0]],[[5,1],[-1,0],[-1,0]],[[-1,0]]*3])
        raw=paths.clone()
        paths[:,:,0].clamp_(min=0)
        y=prefix(q,paths,torch.tensor([2,1,0]))
        self.assertEqual(y.flatten(1).tolist(),[[-1.,1.,0.,0.,0.,0.],[0.,0.,0.,0.,0.,1.],[0.]*6])
        self.assertEqual(int((raw[:,:,0]==-1).sum()),6)
        self.assertTrue(q.eq(0).all())

    def test_stop_and_edit_masks(self):
        m=build(POLICY).eval().requires_grad_(False)
        y=torch.randn(1,320,16,16)
        roi=torch.zeros(1,1,256,256)
        roi[:,:,96:100,80:84]=1
        inp=Inputs(torch.zeros(1,3,256,256),roi,y,y.round(),torch.zeros_like(y),torch.ones_like(y))
        m.base.stop[-1].weight.zero_()
        m.base.stop[-1].bias.fill_(-4)
        m.head.mlp[-1].weight.zero_()
        m.head.mlp[-1].bias.fill_(2.)
        z,_=m.rollout(inp,32)
        self.assertTrue(z.equal(inp.q))
        path,q0,t=force32(m,inp)
        self.assertEqual(t,0)
        self.assertEqual(len(set(k for k,d in path)),32)
        self.assertEqual(int(q0.ne(inp.q).sum()),32)
        m.head.mlp[-1].bias.fill_(-2.)
        q,actions=m.rollout(inp,32)
        self.assertTrue(q.equal(q0))
        self.assertEqual(path,[[int(a.index),int(a.delta)] for a in actions])
        z,_=m.rollout(inp._replace(roi=torch.zeros_like(roi)),32)
        self.assertTrue(z.equal(inp.q))
        z,_=m.rollout(inp,0)
        self.assertTrue(z.equal(inp.q))


class RewardArithmetic(unittest.TestCase):
    def test_sparse_state_replay_and_action_mask(self):
        # Synthetic tensors and a zero-reward batch only. Exercise replay
        # with a partial microbatch, including an inactive STOP segment.
        from rl_policy28 import Options,optimizer,sample,update
        fix_precision()
        torch.manual_seed(203)
        net=build(POLICY).eval()
        with torch.no_grad():
            net.base.stop[-1].bias.fill_(-15)
            net.head.mlp[-1].weight.zero_()
            net.head.mlp[-1].bias.zero_()
        cfg=Options(group=3,images=1,passes=2,cap=3,micro=2,
                    end_temperature=.08,anneal_steps=2)
        temps=cfg.move_temperature(torch.tensor([2,1,0,2]))
        self.assertTrue(torch.allclose(temps[:,0],torch.tensor([.08,.115,.15,.08])))
        self.assertEqual(cfg.move_temperature(32),.08)
        self.assertEqual(Options().move_temperature(32),.15)
        opt=optimizer(net,cfg)
        y=torch.randn(1,320,16,16)
        roi=torch.zeros(1,1,256,256)
        roi[:,:,50:54,123:127]=1
        inp=Inputs(torch.zeros(1,3,256,256),roi,y,y.round(),-y,torch.ones_like(y))
        for _ in range(12):
            x=sample(net,inp,cfg)
            if x.length.min()==0 and x.length.max()>=2:
                break
        self.assertEqual(int(x.length.min()),0)
        self.assertGreaterEqual(int(x.length.max()),2)
        prior=[v.detach().clone() for v in net.parameters()]
        stats=update(net,opt,inp,x,torch.zeros_like(x.old),cfg)
        for step in stats:
            self.assertLess(step['max_log_ratio'],.001)
            self.assertEqual(step['norm'],0)
            self.assertEqual(step['decisions'],int(x.valid.sum()))
        self.assertTrue(all(a.equal(b) for a,b in zip(prior,net.parameters())))

    def test_guard_and_credit(self):
        opt=Terms()
        x=torch.tensor([[100.,130.,4000.]])
        d=torch.tensor([[100.,130.,4000.],[85.,90.,4000.],[100.,130.,4100.]])
        q=opt.quality_score(x,d)
        self.assertTrue(float(q[0])==0 and float(q[1])>0>float(q[2]))
        final=opt.terminal(q[1].expand(3),torch.tensor([0.,1.,5.]),torch.tensor([3.,3.,3.]))
        self.assertTrue(float(final[0])>0>float(final[1])>float(final[2]))
        t=torch.arange(3)
        u=opt.potential(q,torch.tensor([0.,5.,-4.]),t)
        self.assertTrue(torch.allclose(u.diff().sum(),u[-1]))
        valid=torch.tensor([[[1,1,1]],[[0,1,1]],[[0,0,1]]],dtype=torch.bool)
        adv=relative(torch.tensor([[[0.,1.,1.]],[[0.,0.,1.]],[[0.,0.,0.]]]),
                     valid,torch.tensor([[0.,1.,2.]]),torch.ones(1),opt)
        self.assertTrue(adv[~valid].eq(0).all() and adv.isfinite().all())
        self.assertTrue(float(adv[0,0,0])<0<float(adv[0,0,2]))

    def test_factored_distribution_and_clip(self):
        scores=torch.tensor([[-torch.inf,2.,0.]]).expand(3,3)
        stop=torch.tensor([.4]).expand(3)
        ids=torch.tensor([-1,1,2])
        z=decision_logprob(scores,stop,ids,.8,.9)
        self.assertAlmostEqual(float(torch.exp(z).sum()),1.,places=6)
        self.assertAlmostEqual(float(z[0].exp()),float(torch.sigmoid(stop[0]/.9)),places=6)
        base=torch.tensor([.1,.9]).log()
        v,r=clipped_objective(torch.tensor([.3,.4]).log(),base,torch.tensor([1.,-1.]))
        self.assertTrue(torch.allclose(v,torch.tensor([1.2,-.8])))


if __name__=='__main__':
    unittest.main()
