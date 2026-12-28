"""Check that adding the stop head cannot change any move or use future edits."""
import unittest
import torch
from halt import PrefixPolicy
from test_policy import toy
from fit_endpoints import examples


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(693)

    @torch.no_grad()
    def test_invariant(self):
        model=PrefixPolicy(dict(kind='aligned'))
        model.base.kernel.normal_(std=.1)
        model.base.stop[-1].weight.zero_()
        model.base.stop[-1].bias.fill_(-10.)
        model.head.mlp[-1].weight.zero_()
        model.head.mlp[-1].bias.fill_(-10.)
        x=toy()
        for k in [1,4,8]:
            ref,path=model.base.rollout(x,k)
            result,other=model.rollout(x,k)
            self.assertTrue(torch.equal(ref,result))
            self.assertEqual(path,other)
        model.head.mlp[-1].bias.fill_(2.)
        result,other=model.rollout(x,8)
        self.assertTrue(result.equal(x.q))
        self.assertEqual(int(other[0].index),-1)
        s=model.prepare(x)
        q=ref
        first=model.base.predict(s,q,32)
        capped=model.predict(s,q,32)
        self.assertTrue(first.logits.equal(capped.logits))
        self.assertTrue(first.stop.lt(0).all() and capped.stop.gt(0).all())

    def test_labels(self):
        inp=torch.zeros(3,32,15)
        _,y,w=examples(dict(input=inp,target=torch.tensor([0,4,32]),length=torch.tensor([8,7,32])))
        self.assertTrue(y[0].eq(1).all() and y[2].eq(0).all())
        self.assertTrue(y[1,:4].eq(0).all() and y[1,4:].eq(1).all())
        self.assertTrue(w[1,7:].eq(0).all())
        torch.testing.assert_close(w.sum(1),torch.ones(3))


if __name__=='__main__':
    unittest.main(verbosity=2)
