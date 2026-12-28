"""CPU checks only. No training, real images, or FTIC weights are used."""
import math
import unittest

import torch

from policy import (CELLS, CHANNELS, LOCAL, OUTSIDE, STOP, Inputs, Move, ROIPolicy,
                    encode_one, regions, start)


def toy(batch=1):
    x = torch.rand(batch, 1, 256, 256)
    mask = torch.zeros_like(x)
    mask[:, :, 128, 128] = 1
    y = torch.randn(batch, CHANNELS, 16, 16)
    return Inputs(x, mask, y, y.round(), y * .5, y.abs() + .01)


def move(index, sign):
    return Move(torch.tensor([index]), torch.tensor([sign]))


def controlled(route=LOCAL, *, outside=True):
    # A uniform, analytically checkable model. Force a particular route for argmax.
    model = ROIPolicy(allow_outside=outside).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        if route is not None:
            model.route.bias[route] = 10
    return model


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(1729)

    def setUp(self):
        self.ctx = torch.inference_mode()
        self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)

    def test_single_pixel_corner_and_overlaps(self):
        m = torch.zeros(4, 1, 256, 256)
        m[0, 0, 129, 130] = 1
        m[1, 0, 0, 255] = 1
        m[2, 0, 127:129, 127:129] = 1
        cells, near = regions(m)
        self.assertEqual(cells.flatten(1).sum(1).tolist(), [1, 1, 4, 0])
        self.assertEqual(near.flatten(1).sum(1).tolist(), [9, 4, 16, 0])
        self.assertTrue(cells[1, 0, 0, 15])

    def test_normalized_conditional_probabilities(self):
        model = controlled(None)
        s = model.prepare(toy())
        initial = start(s)
        local = model.step(s, initial, forced=move(8*16+8, -1))
        outer = model.step(s, initial, forced=move(0, 1))
        stop = model.step(s, initial, forced=move(-1, 0))
        self.assertAlmostEqual(float(local.log_prob), -math.log(3*9*640), places=5)
        self.assertAlmostEqual(float(outer.log_prob), -math.log(3*247*640), places=5)
        self.assertAlmostEqual(float(stop.log_prob), -math.log(3), places=5)
        total = local.log_prob.exp()*9*640 + outer.log_prob.exp()*247*640 + stop.log_prob.exp()
        self.assertAlmostEqual(float(total), 1., places=5)
        nxt = model.step(s, local.state, forced=move(CELLS + 8*16+8, 1))
        self.assertAlmostEqual(float(nxt.log_prob), -math.log(3*9*638), places=5)

    def test_exact_edits_duplicate_and_stop(self):
        policy = ROIPolicy()
        s = policy.prepare(toy())
        i = 292*CELLS + 7*16 + 8
        j = 205*CELLS + 7*16 + 8
        a = policy.step(s, start(s), forced=move(i, -1))
        b = policy.step(s, a.state, forced=move(j, 1))
        self.assertEqual(int(a.state.edits.abs().sum()), 1)
        self.assertEqual(int(b.state.edits.abs().sum()), 2)
        self.assertEqual(float(b.state.edits[0, 292, 7, 8]), -1)
        self.assertEqual(float(b.state.edits[0, 205, 7, 8]), 1)
        for sign in (-1, 1):
            with self.assertRaises(ValueError):
                policy.step(s, a.state, forced=move(i, sign))
        end = policy.step(s, b.state, forced=move(-1, 0))
        self.assertTrue(end.state.stopped.item())
        with self.assertRaises(ValueError):
            policy.step(s, end.state, forced=move(0, 1))

    def test_budget_is_a_cap(self):
        model = controlled()
        inp = toy()
        old = inp.q.clone()
        for steps in (0, 1, 4, 8, 16, 24, 32):
            q, moves = model.rollout(inp, steps)
            self.assertEqual(len(moves), steps)
            self.assertEqual(int((q-old).abs().sum()), steps)
            self.assertLessEqual(float((q-old).abs().max()), 1.)
            self.assertTrue(q.equal(q.round()))
            self.assertEqual(len({int(a.index) for a in moves}), steps)
        self.assertTrue(inp.q.equal(old))
        for steps in (-1, 33, 3.5, True):
            with self.assertRaises(ValueError):
                model.rollout(inp, steps)
        s = model.prepare(inp)
        with self.assertRaises(ValueError):
            model.step(s, start(s), steps=0, forced=move(0, 1))
        q, actions = controlled(STOP).rollout(inp)
        self.assertTrue(q.equal(inp.q))
        self.assertEqual(len(actions), 1)

    def test_no_roi_full_roi_and_mixed_batch(self):
        inp = toy(3)
        inp.roi[0].zero_()
        inp.roi[1].fill_(1)
        model = controlled(OUTSIDE)
        s = model.prepare(inp)
        a = model.step(s, start(s))
        self.assertEqual(a.action.index.tolist()[0], -1)
        self.assertEqual(a.action.index.tolist()[2], 0)
        self.assertTrue(a.log_prob.isfinite().all())
        self.assertEqual(a.log_prob[0], 0.)
        b = model.step(s, a.state, sample=True)
        self.assertTrue(b.log_prob.isfinite().all())
        self.assertTrue(b.state.stopped[0])
        self.assertFalse(b.state.edits[0].any())
        with self.assertRaises(ValueError):
            model.step(s, start(s), forced=Move(torch.tensor([0, 0, 0]), torch.ones(3).long()))

    def test_no_background_variant(self):
        policy = controlled(LOCAL, outside=False)
        s = policy.prepare(toy())
        with self.assertRaises(ValueError):
            policy.step(s, start(s), forced=move(0, 1))
        for _ in range(10):
            a = policy.step(s, start(s), sample=True)
            if a.action.index.item() >= 0:
                self.assertTrue(s.local[0, a.action.index.item() % 256])

    def test_replay_and_order_independence(self):
        policy = ROIPolicy().eval()
        s = policy.prepare(toy())
        a, b, c = move(0, 1), move(410, -1), move(17, 1)
        def prob(first, second):
            st = policy.step(s, start(s), forced=first).state
            st = policy.step(s, st, forced=second).state
            return policy.step(s, st, forced=c).log_prob
        torch.testing.assert_close(prob(a,b), prob(b,a))
        for sampling in (False, True):
            chosen = policy.step(s, start(s), sample=sampling)
            replay = policy.step(s, start(s), forced=chosen.action)
            torch.testing.assert_close(chosen.log_prob, replay.log_prob)
            torch.testing.assert_close(chosen.state.edits, replay.state.edits)
        self.assertTrue(all(p.grad is None for p in policy.parameters()))

    def test_reject_invalid_labels_and_shapes(self):
        model = ROIPolicy()
        inp = toy()
        s = model.prepare(inp)
        for act in [move(0, 0), move(-1, 1), move(-2, 0), move(81920, 1), move(0, 2)]:
            with self.assertRaises(ValueError):
                model.step(s, start(s), forced=act)
        with self.assertRaises(ValueError):
            model.prepare(inp._replace(roi=inp.roi * .25))
        with self.assertRaises(ValueError):
            model.prepare(inp._replace(q=inp.q+1))
        with self.assertRaises(ValueError):
            model.prepare(inp._replace(mu=inp.mu[:, :-1]))
        with self.assertRaises(ValueError):
            model.prepare(inp._replace(image=inp.image[:, :, ::2, ::2]))

    def test_one_encoder_pass_and_packet_guard(self):
        policy = controlled()
        inp = toy()
        z = torch.zeros(1, 192, 4, 4)
        calls = []
        hook = policy.fuse.register_forward_hook(lambda *args: calls.append(1))
        class DummyCoder:
            # No decode() or synthesis method is available.
            def __init__(self, size):
                self.size, self.calls = size, 0
            def encode(self, q, hyper):
                self.calls += 1
                assert hyper is z and q.equal(q.round())
                return b'a'*10 if self.calls == 1 else b'b'*self.size
        for length in (9, 10, 11):
            coder = DummyCoder(length)
            buf, q = encode_one(policy, inp, z, coder, steps=8)
            self.assertEqual(buf, b'b'*length if length<=10 else b'a'*10)
            self.assertEqual(q.equal(inp.q), length>10)
            self.assertEqual(coder.calls, 2)
        self.assertEqual(len(calls), 3)
        for steps, roi in [(0, inp.roi), (5, torch.zeros_like(inp.roi))]:
            coder = DummyCoder(8)
            buf, q = encode_one(policy, inp._replace(roi=roi), z, coder, steps)
            self.assertEqual(buf, b'a'*10)
            self.assertTrue(q.equal(inp.q))
            self.assertEqual(coder.calls, 1)
        self.assertEqual(len(calls), 3)
        hook.remove()


if __name__ == '__main__':
    unittest.main(verbosity=2)
