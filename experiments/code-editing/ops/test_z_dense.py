"""Synthetic tests of the extra loss. No optimizer, training or external data."""
import unittest
import torch

from z_dense_fit import objectives


class ScoreLoss(unittest.TestCase):
    def test_signs_ties_and_masks(self):
        valid = torch.tensor([[True, True, True, False]])
        scores = torch.tensor([[2., 2., 2., 2., -torch.inf]], requires_grad=True)
        gains = torch.tensor([[3., -3., 0., torch.nan]])
        ce, aux = objectives(scores, valid, torch.tensor([1]), gains)
        self.assertTrue(torch.isfinite(ce + aux))
        aux.backward()
        # Positive edits push the logit up, harmful ones down, padded ones get no gradient.
        self.assertLess(scores.grad[0, 1], 0)
        self.assertGreater(scores.grad[0, 2], 0)
        self.assertTrue(torch.equal(scores.grad[0, 3:], torch.zeros(2)))
        self.assertEqual(scores.grad[0, 0].item(), 0.)

    def test_mean_per_state(self):
        valid = torch.tensor([[True, False], [True, True]])
        scores = torch.tensor([[1., 3., -torch.inf], [3., 4., 4.]])
        gains = torch.zeros((2, 2))
        ce, aux = objectives(scores, valid, torch.tensor([1, 2]), gains)
        self.assertAlmostEqual(aux.item(), (1.5 + .5) / 2)
        other = objectives(scores + 8., valid, torch.tensor([1, 2]), gains)
        torch.testing.assert_close((ce, aux), other)

    def test_known_solution(self):
        gains = torch.tensor([[10., -1., 0., 100.]])
        scores = torch.cat((torch.zeros((1, 1)), gains.asinh()), 1)
        ce, aux = objectives(scores, torch.ones_like(gains, dtype=torch.bool), torch.tensor([4]), gains)
        self.assertEqual(aux.item(), 0.)
        torch.testing.assert_close(ce, -torch.log_softmax(scores, 1)[0, 4])


if __name__ == '__main__':
    unittest.main()
