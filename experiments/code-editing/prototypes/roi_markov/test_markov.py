"""CPU tests, no teacher, codec, images or external files."""
from pathlib import Path
import random
import tempfile
import unittest

import torch
from markov import (StatePolicy, JointPolicy, from_checkpoint, initialize, action_id,
                    rate_features)
from test_policy import toy
from states import batches,initial_states,merge,prefix
from fit import save


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(712)

    def test_warm_start(self):
        base=JointPolicy()
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'start.pt'
            save(base,dict(dim=32,head='pair'),1,file)
            arch=dict(kind='state',dim=32,head='pair')
            student=initialize(arch,file)
            save(student,arch,0,file)
            restored=from_checkpoint(file)
        inp=toy(2)
        orig,updated=base.prepare(inp),restored.prepare(inp)
        q=inp.q.clone()
        for step in (0,1,2):
            old=base.predict(orig,q,8)
            new=restored.predict(updated,q,8)
            self.assertTrue(old.logits.equal(new.logits))
            self.assertTrue(old.stop.equal(new.stop))
            q,_,_=base.step(orig,q,torch.ones(2,dtype=torch.bool),8)
        self.assertTrue(base.rollout(inp,8)[0].equal(restored.rollout(inp,8)[0]))

    def test_no_order_input_and_no_future(self):
        model=StatePolicy().eval()
        torch.nn.init.normal_(model.mix[-1].weight,std=.02)
        torch.nn.init.normal_(model.budget[-1].weight,std=.02)
        inp=toy()
        scene=model.prepare(inp)
        hist=torch.tensor([[[16,-1],[258,1],[88,-1]]])
        t=torch.tensor([2])
        q=prefix(inp.q,hist,t)
        same=prefix(inp.q,hist[:,[1,0,2]],t)
        self.assertTrue(q.equal(same))
        first=model.predict(scene,q,32)
        other=model.predict(scene,same,32)
        self.assertTrue(first.logits.equal(other.logits) and first.stop.equal(other.stop))
        changed=prefix(inp.q,hist*torch.tensor([1,-1]),t)
        flip=model.predict(scene,changed,32)
        self.assertTrue(first.logits.isfinite().equal(flip.logits.isfinite()))
        self.assertFalse(first.logits.equal(flip.logits))
        self.assertEqual(int(first.logits.isneginf().sum()),4)
        self.assertFalse(first.logits.equal(model.predict(scene,q,3).logits))
        self.assertEqual(q.flatten()[88],inp.q.flatten()[88])

    def test_rollout_and_cap(self):
        net=StatePolicy().eval()
        with torch.no_grad():
            net.stopper[-1].weight.zero_()
            net.stopper[-1].bias.fill_(-100)
        inp=toy(2)
        inp.roi[1].zero_()
        q,moves=net.rollout(inp,32)
        self.assertEqual(len(moves),32)
        self.assertEqual(int(q.ne(inp.q).sum()),32)
        self.assertEqual(len(set(m.index[0].item() for m in moves)),32)
        self.assertTrue(q[1].equal(inp.q[1]))
        self.assertTrue(all(m.index[1]==-1 and m.delta[1]==0 for m in moves))
        q2,act,active=net.step(net.prepare(inp),q,torch.tensor([True,False]),32)
        self.assertTrue(q2.equal(q) and (act.index==-1).all() and not active.any())
        self.assertTrue(net.rollout(inp,0)[0].equal(inp.q))
        with self.assertRaises(ValueError):
            net.rollout(inp,33)

    def test_rate_and_shared_scene(self):
        model=StatePolicy().eval()
        inp=toy(2)
        scene=model.prepare(inp)
        q=inp.q.clone()
        q[0,1,1,1]+=1
        q[1,2,1,1]-=1
        shared=model.predict(scene,q,32,torch.arange(2))
        solo=model.predict(scene,q,32)
        self.assertTrue(shared.logits.equal(solo.logits))
        linear,sym=rate_features(inp).unbind(1)
        def cost(v):
            r=(v-inp.mu).abs()
            sigma=inp.sigma.clamp_min(.01)*2**.5
            p=.5*(torch.erfc((r-.5)/sigma)-torch.erfc((r+.5)/sigma))
            return -p.clamp_min(1/65536).log2()
        d=q-inp.q
        torch.testing.assert_close(linear*d+sym*d.abs(),cost(q)-cost(inp.q),atol=1.e-5,rtol=1.e-5)

    def test_sampling_preserves_scene_and_updates(self):
        offline=[[0,1,2,3],[4,5],[6,7,8,9,10]]
        visits=[[0,1],[2],[3,4]]
        images=[0]*4+[1]*2+[2]*5+[0,0,1,2,2]
        a=list(batches(offline,None,2,2,random.Random(1)))
        b=list(batches(offline,visits,2,2,random.Random(1),1.))
        self.assertEqual([x[:2] for x in a],[x[:2] for x in b])
        self.assertEqual(sorted(i for _,_,rows in a for i in rows),list(range(11)))
        for im,owners,rows in b:
            for ix,r in zip(owners,rows):
                self.assertEqual(images[r],im[ix])
                self.assertGreaterEqual(r,11)


if __name__=='__main__':
    unittest.main(verbosity=2)
