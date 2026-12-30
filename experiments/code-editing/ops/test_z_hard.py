"""Synthetic loss tests. No data collection, optimizer or model training."""
import unittest
import torch
from z_hard_fit import objectives


def test_values(scores, gains, valid=None):
    x = torch.tensor([scores], requires_grad=True, dtype=torch.float32)
    g = torch.tensor([gains], dtype=torch.float32)
    mask = torch.tensor([valid], dtype=torch.bool) if valid is not None else torch.ones_like(g, dtype=torch.bool)
    return x, objectives(x, mask, torch.tensor([1]), g)


class HardTest(unittest.TestCase):
    def test_only_most_overvalued_harmful_edit_is_penalized(self):
        # The very costly harmful edit outranks a slightly higher but nearly neutral one.
        x, (ce, rank, neg, gaps) = test_values([0, 0, 3, 2, 7], [3., -.01, -8., 1.])
        self.assertEqual(neg.item(), 3)
        self.assertTrue((gaps > 0).all())
        rank.backward()
        self.assertLess(x.grad[0,1], 0.)
        self.assertGreater(x.grad[0,3], 0.)
        self.assertEqual(x.grad[0,2], 0.)
        self.assertEqual(x.grad[0,4], 0.)
        torch.testing.assert_close(ce, -x.log_softmax(1)[0,1])

    def test_no_penalty_after_margins_are_met(self):
        x, (_, rank, _, gaps) = test_values([0, 5, -5], [2., -2.])
        rank.backward()
        self.assertEqual(rank.item(), 0.)
        self.assertTrue((x.grad==0).all())

    def test_noop_gets_a_two_sided_signal(self):
        for s, want in [([0., 5., 1.], -1), ([0., -2., -5.], 1)]:
            x, (_, rank, _, _) = test_values(s, [2., -2.])
            rank.backward()
            self.assertEqual(int(x.grad[0,0].sign()), want)

    def test_mask_neutral_shift_and_tie(self):
        g = [1., -1., -1., -.00001, torch.nan]
        valid = [True, True, True, True, False]
        scores = [1., 2., 3., 3., 10., -torch.inf]
        x, before = test_values(scores, g, valid)
        _, after = test_values([s+3 for s in scores], g, valid)
        self.assertEqual(before[2].item(), 2)
        torch.testing.assert_close(before, after)
        (before[0] + before[1]).backward()
        self.assertTrue(torch.isfinite(x.grad).all() and x.grad[0,-1] == 0.)

    def test_reject_missing_harmful_labels(self):
        with self.assertRaises(ValueError):
            test_values([0., 1., 0.], [1., 0.])


if __name__ == '__main__':
    unittest.main()
