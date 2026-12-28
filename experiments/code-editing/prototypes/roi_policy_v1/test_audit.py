"""Small data-free checks of the rule, packet replay and paired analysis."""
import copy
import unittest

import torch

from audit_frames import round_rule, replay, row_plan
from report_frames import summarize


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.y = torch.zeros(1, 320, 16, 16)
        self.roi = torch.zeros(1, 1, 256, 256, dtype=torch.bool)
        self.roi[:, :, 31, 15:18] = True
        self.y[0, 9, 1, 1] = -.49
        self.y[0, 10, 1, 1] = 1.55
        self.y[0, 11, 1, 1] = -.51
        self.y[0, 5, 9, 9] = .499

    def test_rule_and_replay(self):
        acts = round_rule(self.y, self.roi, 32)
        self.assertEqual(acts, [[9*256+17,-1], [11*256+17,1], [10*256+17,-1]])
        self.assertEqual(round_rule(self.y, ~torch.ones_like(self.roi), 5), [])
        self.assertEqual(round_rule(self.y, self.roi, 1), acts[:1])
        q, stats = replay(self.y, self.roi, acts)
        self.assertEqual(stats, dict(local=3, core=3, toward=3, to_zero=1, from_zero=1,
                                    new_channel=1, lost_channel=1))
        self.assertEqual(q[0, 11, 1, 1], 0)
        self.assertEqual(q[0, 10, 1, 1], 1)
        self.assertEqual(q[0, 9, 1, 1], -1)
        with self.assertRaises(AssertionError):
            replay(self.y, self.roi, acts+acts)
        with self.assertRaises(AssertionError):
            replay(self.y, self.roi, [[9,2]])

    def test_budgets(self):
        labels = dict(original_sha='a', teacher_sha='b', moves=[[9,-1]])
        source = [dict(method='L'), dict(method='BC_1',action_list=[[96,1]],trial_sha='c')]
        plan = row_plan(labels, self.y, self.roi, source, [1,32])
        self.assertEqual(plan[-1], ('BC_1', [[96,1]], 'c'))
        self.assertEqual([len(a) for _,a,_ in plan], [0,1,1,3,1])

    def test_paired(self):
        rows = []
        for i in (1,2):
            base = dict(target=2, sse=4*i, bg=100, size=10, edits=0)
            rows.append(dict(name=str(i), method='L', raw=base, sent=base,
                             fallback=False, moves=[], count={}))
            raw = dict(base, size=9*i, sse=i, edits=1)
            rows.append(dict(name=str(i), method='BC_1', raw=raw, sent=base if i==2 else raw,
                             fallback=i==2, moves=[[7,1]], count={}))
        m = summarize(rows, samples=200)['methods']['BC_1']
        self.assertAlmostEqual(m['raw']['gain'], 6.02059991328)
        self.assertAlmostEqual(m['sent']['gain'], 1.249387366)
        self.assertEqual(m['sent']['byte_delta'], -1)
        self.assertEqual(m['sent']['same'], 1)
        wrong = copy.deepcopy(rows)
        wrong[-1]['sent'] = wrong[-1]['raw']
        with self.assertRaises(AssertionError):
            summarize(wrong, samples=100)


if __name__ == '__main__':
    unittest.main()
