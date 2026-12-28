"""CPU checks of the explicitly aligned dense policy."""
import unittest
import torch
import torch.nn.functional as F
from aligned import AlignedPolicy,gated,pooled_filters,position_major
from test_policy import toy
from joint import action_id


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(914)
        torch.set_num_threads(2)

    def test_alignment(self):
        maps=torch.randn(320,64,64)
        k=pooled_filters(maps)
        delta=torch.zeros(1,320,16,16)
        delta[0,1,0,0]=1
        delta[0,11,5,9]=-1
        delta[0,179,15,15]=1
        # A direct synthetic reference checks the signs, orientation, padding
        # and boundary clipping of the pooled channel embeddings.
        reference=F.conv_transpose2d(delta,maps[:,None],stride=16,padding=24)
        expected=F.pixel_unshuffle(F.avg_pool2d(reference,2)*2,8)
        torch.testing.assert_close(F.conv2d(delta,k,padding=2),expected)
        gate=torch.rand_like(expected)
        x=torch.randn_like(delta)
        left=(F.conv2d(x,k,padding=2)*expected*gate).sum()
        right=(x*gated(delta,gate,k)).sum()
        torch.testing.assert_close(left,right,atol=.03,rtol=1.e-4)

    def test_share_joint_mask_and_order(self):
        x=toy(2)
        student=AlignedPolicy()
        student.kernel.normal_(std=.08)
        scene=student.prepare(x)
        q=x.q.detach().clone()
        q[0,7,8,9]+=1
        q[1,8,7,6]-=1
        direct=student.predict(scene,q,32)
        ix=torch.tensor([1,0,0,1])
        multiple=student.predict(scene,q[ix],torch.full_like(ix,32),ix)
        torch.testing.assert_close(multiple.logits,direct.logits[ix],atol=1.e-5,rtol=1.e-5)
        self.assertEqual(multiple.logits.shape,(4,256,640))
        self.assertEqual(multiple.logits.isneginf().sum().item(),8)
        flipped=student.predict(scene,x.q-(q-x.q),32)
        self.assertFalse(direct.logits.equal(flipped.logits))
        self.assertTrue(direct.logits.isfinite().equal(flipped.logits.isfinite()))
        self.assertTrue(torch.isfinite(direct.stop).all())
        self.assertTrue(direct.logits[0,8*16+9,14:16].isneginf().all())
        target,moves=student.rollout(x,4)
        self.assertLessEqual(int(target.ne(x.q).sum()),8)
        self.assertTrue((target-x.q).abs().max()<=1.)

    def test_frozen_hint_and_no_teacher_at_inference(self):
        from hints import GuidedPolicy
        x=toy()
        ref=AlignedPolicy()
        ref.kernel.normal_(std=.05)
        model=GuidedPolicy()
        missing,extra=model.load_state_dict(ref.state_dict(),strict=False)
        self.assertFalse(extra)
        self.assertTrue(all(k.startswith('hint.') for k in missing))
        self.assertFalse(any(p.requires_grad for p in model.hint.parameters()))
        a=ref.prepare(x)
        b=model.prepare(x)
        torch.testing.assert_close(a.slope,b.slope)
        torch.testing.assert_close(ref.predict(a,x.q,32).logits,model.predict(b,x.q,32).logits)
        model.hint.requires_grad_(True)
        model.prepare(x).slope.square().sum().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.hint.parameters()))

    def test_backward(self):
        net=AlignedPolicy()
        net.kernel.normal_(std=.1)
        x=toy()
        scene=net.prepare(x)
        pred=net.predict(scene,x.q,32)
        loss=-pred.logits.flatten(1).log_softmax(1)[0,44]+F.softplus(pred.stop).mean()
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))
        self.assertIsNone(net.kernel.grad)


if __name__=='__main__':
    unittest.main(verbosity=2)
