"""CPU invariants for the rollout population and the full DAgger dataset."""
import random
import unittest
import torch

from collect_fraction import sample_decisions, CAP
from states import batches, merge
from fit import parser


class Fraction(unittest.TestCase):
    def test_population(self):
        paths = {'stop0': [], 'stop1': [(20, 1)],
                 'stop31': [(i, -1) for i in range(31)],
                 'cap32': [(i, 1) for i in range(CAP)]}
        pool = set()
        for seed in range(80):
            chosen, n, count = sample_decisions(paths, seed)
            self.assertEqual((n, count), (67, 20))
            self.assertEqual(chosen, sample_decisions(paths, seed)[0])
            self.assertEqual(sum(map(len, chosen.values())), count)
            for name, times in chosen.items():
                self.assertEqual(times, sorted(set(times)))
                pool.update((name, t) for t in times)
        self.assertEqual(len(pool), n)
        self.assertIn(('stop0', 0), pool)
        self.assertIn(('stop31', 31), pool)
        self.assertNotIn(('cap32', 32), pool)

    def test_thirty_percent_total(self):
        for n in range(1, 101):
            paths = {str(i): [] for i in range(n)}
            selected, visits, count = sample_decisions(paths, 884)
            self.assertEqual(visits, n)
            self.assertEqual(count, sum(map(len, selected.values())))
            self.assertLessEqual(abs(10*count - 3*n), 5)

    def test_full_epoch(self):
        def source(rows):
            ids = torch.tensor(rows)
            return ({'image': ids, 't': torch.arange(len(ids))},
                    [(ids == j).nonzero()[:, 0].tolist() for j in range(3)])
        demo = source([0, 0, 1, 2, 2])
        # Some images have no selected samples in a specific round.
        r1, r2 = source([0, 2]), source([0, 1, 1])
        joined, slots = merge([demo, merge([r1, r2])])
        for seed in (1, 2):
            order = []
            for images, owners, rows in batches(slots, None, 2, 2, random.Random(seed)):
                self.assertEqual(joined['image'][rows].tolist(), [images[i] for i in owners])
                order.extend(rows)
            self.assertEqual(sorted(order), list(range(10)))

    def test_compatibility(self):
        args = ['--cache', 'cache', '--out', 'out', '--soft', 'soft']
        self.assertFalse(parser().parse_args(args).aggregate)
        self.assertTrue(parser().parse_args(args+['--aggregate']).aggregate)


if __name__ == '__main__':
    unittest.main()
