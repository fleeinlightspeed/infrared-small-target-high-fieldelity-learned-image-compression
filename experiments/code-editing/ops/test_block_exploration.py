"""Compare closed form sampling diagnostics with direct enumeration on tiny policies."""
import itertools
import unittest

import numpy as np

from analyze_block_exploration import draws, EPS


class ExplorationTest(unittest.TestCase):
    def test_all(self):
        for p,q in [([.6,.4,0.],[0.,1.,-1.]),([1.,0.,0.],[0.,2.,-2.]),
                    ([.2,.5,.3],[0.,-.6,.4]),([.2,.2,.6],[0.,0.,-.7]),
                    ([.1,.3,.3,.3],[0.,.2,.2,.2])]:
            p,q=np.array(p),np.array(q)
            for g in (1,2,3,4):
                res=draws(p,q,g)
                exact=dict.fromkeys(res,0.)
                for idx in itertools.product(range(len(p)),repeat=g):
                    weight=p[list(idx)].prod()
                    b=q[list(idx)].max()
                    for key,val in dict(mean_distinct=len(set(idx)),all_same=len(set(idx))==1,
                        hit_best=b>=q.max()-EPS,hit_positive=b>EPS,
                        hit_better_than_greedy=b>q[p.argmax()]+EPS,one_draw_Q=q[idx[0]],
                        best_draw_Q=b,best_draw_or_stop_Q=max(b,0.)).items():
                        exact[key]+=val*weight
                self.assertEqual(set(res),set(exact))
                for key in res:
                    self.assertAlmostEqual(res[key],exact[key],places=11)


if __name__=='__main__':
    unittest.main()
