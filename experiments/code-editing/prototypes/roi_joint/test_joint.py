"""CPU contracts for the joint policy, teacher forcing, and sparse supervision."""
import math
import random
import unittest
from unittest.mock import patch
import torch

from joint import JointPolicy, Prediction, SIZE, action_id, unpack
from targets import prefix, objective
from train import batches
from test_policy import toy
from policy import encode_one


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1729)
        torch.set_num_threads(2)

    def test_all_addresses_round_trip(self):
        joint=torch.arange(SIZE)
        index,delta=unpack(joint)
        self.assertTrue(torch.equal(action_id(index,delta),joint))
        self.assertEqual(int(index.max()),81919)
        self.assertEqual((int(index[641]),int(delta[641])),(1,1))

    def test_distribution_and_update(self):
        x=toy(1)
        net=JointPolicy()
        sc=net.prepare(x)
        result=net.predict(sc,sc.q0,32)
        self.assertEqual(tuple(result.logits.shape),(1,256,640))
        self.assertAlmostEqual(float(result.logits.flatten(1).double().softmax(1).sum()),1.)
        active=torch.tensor([True])
        q,act,alive=net.step(sc,sc.q0,active,32)
        self.assertTrue(alive.item())
        self.assertTrue(torch.equal(action_id(*act),result.logits.flatten(1).argmax(1)))
        self.assertEqual(float((q-x.q).abs().sum()),1.)
        self.assertTrue(torch.equal(sc.q0,x.q))
        now=net.predict(sc,q,32)
        self.assertEqual(int(now.logits.isneginf().sum()),2)
        for d in (act.delta,-act.delta):
            j=action_id(act.index,d)
            self.assertTrue(now.logits.flatten(1)[0,j].isneginf())
        alt=net.predict(sc,x.q-(q-x.q),32)
        self.assertTrue(torch.equal(now.logits.isneginf(),alt.logits.isneginf()))
        self.assertFalse(torch.equal(now.logits,alt.logits))

    def test_global_greedy(self):
        # Cell 3 has two comparable choices, yet the best single move is in cell 9.
        net=JointPolicy()
        sc=net.prepare(toy())
        scores=torch.full((1,256,640),-100.)
        scores[0,3,:2]=1.8
        scores[0,9,7]=2.
        with patch.object(net,'predict',return_value=Prediction(scores,torch.tensor([-1.]))):
            _,(i,d),_=net.step(sc,sc.q0,torch.tensor([True]),32)
            self.assertEqual((int(i),int(d)),(3*256+9,1))

    def test_prefix_no_future(self):
        original=torch.zeros(3,4)
        a=torch.tensor([[[3,1],[2,-1],[0,1]]]*3)
        produced=prefix(original,a,torch.arange(3))
        self.assertTrue(torch.equal(produced,torch.tensor([[0,0,0,0],[0,0,0,1],[0,0,-1,1]])))
        self.assertEqual(original.count_nonzero(),0)

    def test_diagnostic_padding(self):
        from diagnose import history_only
        old=torch.tensor([[[42,1],[13,-1],[-1,0]]])
        ref=history_only(old)
        self.assertEqual(ref.tolist(),[[[42,1],[13,-1],[0,0]]])
        state=prefix(torch.zeros(1,64),ref,torch.tensor([1]))
        self.assertEqual(state[0,42],1.)
        self.assertEqual(state.count_nonzero(),1)
        self.assertEqual(old[0,2,0],-1)

    def test_global_soft_and_hard(self):
        x=torch.tensor([[[1.,0.],[2.,3.]]],requires_grad=True)
        stop=torch.tensor([-.5],requires_grad=True)
        z=torch.tensor([[2.,4.,-torch.inf]])
        ids=torch.tensor([[2,3,0]])
        loss,hard=objective(Prediction(x,stop),ids,z,torch.tensor([False]),2.)
        expected=-((z[:,:2]/2).softmax(1)*x.flatten(1).log_softmax(1)[:,2:]).sum()+torch.nn.functional.softplus(stop)
        self.assertTrue(torch.allclose(loss,expected))
        loss0,_=objective(Prediction(x,stop),ids,z,torch.tensor([False]),0.)
        self.assertTrue(torch.allclose(loss0,hard))
        loss.backward()
        self.assertGreater(x.grad[0,0,0],0.)
        self.assertGreater(stop.grad.item(),0.)

    def test_stop_and_invalid_padding(self):
        x=torch.tensor([[[-torch.inf,1.,2.]]]*2,requires_grad=True)
        stop=torch.zeros(2,requires_grad=True)
        z=torch.tensor([[2.,-torch.inf],[0.,-torch.inf]])
        ids=torch.tensor([[2,0],[0,0]])
        loss,_=objective(Prediction(x,stop),ids,z,torch.tensor([False,True]),4.)
        self.assertTrue(loss.isfinite().all())
        self.assertAlmostEqual(float(loss[1]),math.log(2),places=6)
        loss.sum().backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertFalse(x.grad[1].any())
        self.assertLess(stop.grad[1],0.)

    def test_coverage_all_caps(self):
        lengths=[1,2,5,8,31,32,32]
        pairs=[]
        for rows,ids,ts,caps in batches(lengths,4,3,random.Random(1729)):
            for j,t,c in zip(ids,ts,caps):
                self.assertTrue(t<c<=32)
                pairs.append((rows[j],t))
        self.assertEqual(sorted(pairs),[(j,t) for j,n in enumerate(lengths) for t in range(n)])

    def test_reuse_and_mixed_stop(self):
        model=JointPolicy()
        x=toy(2)
        x.roi[1].zero_()
        q0=x.q.clone()
        for n in (0,1,4,8,16,32):
            q,actions=model.rollout(x,n)
            self.assertEqual(int((q[0]-q0[0]).abs().sum()),n)
            self.assertEqual(len(set(int(a.index[0]) for a in actions)),n)
            self.assertTrue(q[1].equal(q0[1]))
        self.assertTrue(x.q.equal(q0))
        with self.assertRaises(ValueError):
            model.rollout(x,33)

    def test_shared_scene(self):
        net=JointPolicy()
        x=toy(2)
        scene=net.prepare(x)
        owner=torch.tensor([0,0,1])
        q=x.q[owner].clone()
        q[1,3,2,1]+=1
        packed=net.predict(scene,q,torch.tensor([4,4,4]),owner)
        for i in range(3):
            item=type(x)(*(t[owner[i]:owner[i]+1] for t in x))
            single=net.predict(net.prepare(item),q[i:i+1],4)
            torch.testing.assert_close(single.logits[0],packed.logits[i],atol=2e-5,rtol=1e-4)

    def test_backward_and_guard(self):
        class Coder:
            def encode(self,q,z):
                return b'L' if torch.equal(q,x.q) else b'longer'
        for mode in ('pair','conv'):
            net=JointPolicy(head=mode)
            x=toy()
            y=net.predict(net.prepare(x),x.q,32)
            (y.logits.mean()+y.stop.sum()).backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
            packet,q=encode_one(net,x,torch.ones(1),Coder(),steps=4)
            self.assertEqual(packet,b'L')
            self.assertTrue(q.equal(x.q))


if __name__=='__main__':
    unittest.main()
