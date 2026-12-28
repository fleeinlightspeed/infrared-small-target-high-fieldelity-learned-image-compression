"""Small offline tests for rate integration, paired speeds, and prefix selection."""
import copy
import math
import unittest

import numpy as np

from dynamic_adoption import split
from dynamic_endpoint_study import (FEATURES, fit, design, probabilities, selected,
                                    constant_probability, calibration, verification_rows)
from dynamic_headroom import partition
from dynamic_mechanism import conditional, extract
from dynamic_rates import integrate, rate_change
from dynamic_seam import statistics
from dynamic_timing import contrasted, describe, relative


class AnalysisTests(unittest.TestCase):
    def test_linear_in_log_rate(self):
        rates = np.exp2(np.arange(6))
        y = np.arange(6)*1.3 + 30
        results = integrate({'L':(rates,y), 'offset':(rates,y+1.3), 'half':(rates/2,y)})
        for r in results:
            self.assertAlmostEqual(r['bd_target_db'], 1.3, places=10)
            self.assertAlmostEqual(r['bd_rate_pct'], -50., places=10)
            self.assertAlmostEqual(r['bpp_min'], 1.)
            self.assertAlmostEqual(r['bpp_max'], 16.)
            self.assertAlmostEqual(r['target_min_db'], 31.3)
            self.assertAlmostEqual(r['target_max_db'], 36.5)

    def test_pair_across_steps(self):
        x=[dict(name=str(i),target=2,predicted=2,size=s,sse=a,bg=b)
           for i,(s,a,b) in enumerate([(50,2,10),(60,10,6),(40,4,4)])]
        y=[dict(v,size=s,sse=a,bg=b) for v,(s,a,b) in zip(x,[(51,1,8),(67,16,2),(38,4,2)])]
        sample=np.array([[0,1,2],[1,1,1],[0,0,1],[2,2,2]])
        got=rate_change(x,y,sample)
        self.assertEqual(got['delta_bytes'],6)
        self.assertEqual((got['target_better'],got['target_same'],got['target_worse']),(1,1,1))
        self.assertAlmostEqual(got['target'],10*math.log10(16/21))
        self.assertAlmostEqual(got['full'],10*math.log10(36/33))
        self.assertAlmostEqual(got['target_delete_one_max'],10*math.log10(6/5))
        self.assertAlmostEqual(got['target_delete_one_min'],10*math.log10(14/20))
        self.assertRaises(AssertionError,rate_change,x,y[::-1],sample)
        y[0]['predicted']=5
        self.assertRaises(AssertionError,rate_change,x,y,sample)

    def test_reject_unsupported_integrals(self):
        x, y = np.arange(6)+1., np.arange(6)+30.
        self.assertNotIn('bd_rate_pct', integrate({'L':(x,y), 'S':(x,y+12)})[0])
        self.assertNotIn('bd_target_db', integrate({'L':(x,y), 'S':(x*100,y)})[0])
        for q in (y[::-1], [30,31,32,32,33,34], [30,33,32,32.1,34,35]):
            result = integrate({'L':(x,y), 'S':(x,q)})[0]
            self.assertEqual(result, dict(reference='L', method='S', monotone=False))

    def test_timings(self):
        c = np.array([2.,10.,4.,1.,2.])
        result = relative(c, c*.4)
        self.assertAlmostEqual(result['speedup'], 2.5)
        self.assertAlmostEqual(result['lo'], 2.5)
        self.assertAlmostEqual(result['hi'], 2.5)
        self.assertEqual(result['faster'], 5)
        self.assertEqual(describe(c)['median'], 2.)
        self.assertRaises(AssertionError, describe, [1., math.inf])

    def test_aligned_speed_ratio(self):
        x = [dict(name='a',s='0.001'),dict(name='b',s='0.003')]
        y = [dict(name='a',s='0.002'),dict(name='b',s='0.001')]
        pairs = contrasted(x,y,'X','Y','s',1000)
        self.assertAlmostEqual(pairs['speedup'],4/3)
        self.assertAlmostEqual(pairs['delta_ms'],-.5)
        self.assertEqual(pairs['faster'],1)
        self.assertRaises(AssertionError,contrasted,x,y[::-1],'X','Y','s',1000)
        self.assertRaises(AssertionError,contrasted,x+x,y+y,'X','Y','s',1000)

    def test_box_profile(self):
        counts = np.array([2,1,0])
        weights = np.array([[1,1,1],[3,0,0],[0,2,1]])
        profile = np.array([[8.,12.,16.],[4.,6.,8.],[0.,0.,0.]])
        out = statistics(profile, counts, 1, weights)
        self.assertEqual(out['center'],6.)
        self.assertEqual(out['excess_nearest_lo'],0.)
        self.assertEqual(out['excess_neighbors_hi'],0.)
        profile[1,1] += 3.
        out = statistics(profile,counts,1,weights)
        self.assertEqual(out['excess_nearest'],1.)
        self.assertEqual(out['excess_neighbors'],1.)
        self.assertRaises(AssertionError, statistics, profile, counts, 1, np.array([[0,0,3]]))

    def test_decompose(self):
        def row(i,sse,reason):
            return dict(name=str(i),sse=sse,reason=reason,size=140)
        before = [row(i,10,r) for i,r in enumerate(['accepted','bytes','accepted','quality'])]
        after = [row(i,v,r) for i,(v,r) in enumerate([(11,'accepted'),(4,'accepted'),(12,'quality'),(10,'stop')])]
        rows = split(before,after,np.array([[0,1,2,3],[0,1,1,2],[3,3,3,3]]))
        self.assertEqual([v['images'] for v in rows],[1]*4)
        np.testing.assert_allclose([v['contribution_pct'] for v in rows],[-2.5,15.,-5.,0])
        self.assertEqual(rows[1]['reference_bytes'],1)
        self.assertEqual(rows[2]['method_quality'],1)
        after[3]['sse'] = 11
        self.assertRaises(AssertionError,split,before,after,np.arange(4)[None])

    def test_discard_oversized_and_unsafe(self):
        b = dict(name='x', sha='0'*64, size='100', sse='40', bg='200', pred_sse='50')
        r = dict(b, reason='bytes', edits='0', attempted='3', decisions='5', planned='4',
                 trial_bytes='101', guard_delta='-3')
        trace = dict(name='x', base=b['sha'], sha=b['sha'], reason='bytes', attempted=3, edits=0,
                     initial_w=20., actions=[], prefixes=[])
        for i, (size, quality, err) in enumerate([(90,True,22.),(99,True,25.),
                                                  (101,True,8.),(92,False,3.)], 1):
            trace['actions'].append(dict(step=i, choice=i, freeze=1, no_budget=1, no_error=i,
                                         rank=i, valid=8, symbol_bits=-1., bit_estimate=-i,
                                         delta=1, position=i, predicted_w=21.-i))
            trace['prefixes'].append(dict(step=i, size=size, guard=quality, within=size<=100, gap=0.,
                                          sha=str(i)*64, luma_sha='f'*64, sse=err, pred_sse=30.,
                                          bg=210., delta_w=-i))
        trace['actions'].append(dict(step=5, choice=0, freeze=2, no_budget=0, no_error=2,
                                     rank=3, valid=5))
        decisions, candidates = extract(trace, b, r)
        self.assertEqual([q['step'] for q in candidates], [0,0,2,1])
        self.assertEqual(conditional(decisions)['static_changes'], 4)
        self.assertEqual(sum(q['committed'] for q in decisions), 0)
        self.assertEqual(sum(q['attempted'] for q in decisions), 3)
        self.assertEqual(conditional(decisions)['stops'], 1)
        for k,v in [('sha','b'*64), ('attempted',2), ('edits',1)]:
            bad = copy.deepcopy(trace)
            bad[k] = v
            self.assertRaises(AssertionError, extract, bad, b, r)

    def test_conditional_room(self):
        base=[dict(name='x',reason='bytes',edits=0,attempted=3,sse=5),
              dict(name='y',reason='accepted',edits=2,attempted=2,sse=3)]
        alt=[dict(name='x',step=1,sse=3,eligible=1),dict(name='y',step=2,sse=3,eligible=2)]
        out=partition(base,alt,{'x':{1},'y':{1,2}},np.array([[0,1],[0,0],[1,1]]))
        self.assertEqual(out[1]['share_pct'],100)
        self.assertEqual(out[1]['contribution_pct'],25)
        self.assertEqual(out[1]['shorter'],1)
        self.assertEqual(out[1]['previous'],0)

    def test_use_only_requested_online_records(self):
        rows=[dict(method=rule,name=key) for rule in ('last','calibrated')
              for key in ('fit','val2','val1')]
        names=['val1','val2']
        chosen=verification_rows(rows,names)
        self.assertEqual(set(chosen),set(names))
        self.assertTrue(all(r['method']=='calibrated' for r in chosen.values()))
        self.assertRaises(AssertionError,verification_rows,rows+[rows[-1]],names)
        self.assertRaises(AssertionError,verification_rows,rows[:-1],names)
        self.assertRaises(AssertionError,verification_rows,rows,names+names)

    def test_gate_diagnostics(self):
        samples=[(None,np.asarray(s,float)) for s in ([1,1,1],[],[0])]
        q=constant_probability(samples)
        self.assertEqual(q,.5)
        rows=[]
        for k in ('constant','bits','calibrated'):
            for name,n,label in [('one',1,0.),('many',3,1.)]:
                p=label if k=='calibrated' else q
                rows.append(dict(name=name,n=n,actual=label,predicted=p,method=k,brier=(p-label)**2))
        names={'one','many','empty'}
        results=list(calibration('dev',rows,names))
        self.assertEqual([r['brier'] for r in results],[.25,.25,0.])
        r=results[-1]
        self.assertEqual((r['images'],r['empty'],r['prefixes']),(2,1,4))
        self.assertEqual((r['vs_bits'],r['constant_lo'],r['constant_hi']),(-.25,-.25,-.25))
        rows[-1]['n']=2
        with self.assertRaises(AssertionError):
            list(calibration('dev',rows,names))

    def test_endpoint_fitting(self):
        def example(x,bits,sse):
            row=dict(guard=True,within=bits<=0,sha='1'*64,luma_sha='2'*64,size=15+bits,sse=sse,bg=5)
            inputs=dict(gain=[12.,20.],x=[[-3.,-3.]+[0.]*(len(FEATURES)-2),
                                          [x,x]+[0.]*(len(FEATURES)-2)],valid=[True,True])
            return dict(name='x',base=dict(sha='3'*64,luma_sha='4'*64,size=15,sse=9,bg=5),
                        inputs=inputs,points=[dict(row,within=True,step=1),dict(row,step=2)])
        data=[example(x,x,123.) for x in range(-2,6)]
        more=copy.deepcopy(data)
        for r in more:
            for item in r['points']:
                item['sse']=1.e8
                item['bg']=-500.
        a,b=[fit(design(rows),len(FEATURES)) for rows in (data,more)]
        self.assertEqual(a,b)
        points=np.array(data[-1]['inputs']['x'])
        p=probabilities(points,a)
        self.assertGreater(p[0],p[1])
        choice=selected(data[-1],'calibrated',a)
        self.assertEqual(choice['attempted'],1)
        changed=copy.deepcopy(data[-1])
        changed['points'][0].update(within=False,guard=False)
        v=selected(changed,'calibrated',a)
        self.assertEqual(v['attempted'],choice['attempted'])
        self.assertEqual(v['reason'],'quality')
        self.assertEqual(v['size'],15)

    def test_empty_prediction(self):
        b = dict(name='x', sha='0'*64, size='100', sse='40', bg='200', pred_sse='0')
        r = dict(b, reason='stop', edits='0', attempted='0', decisions='0', planned='0',
                 trial_bytes='0', guard_delta='0')
        trace = dict(name='x', base=b['sha'], sha=b['sha'], reason='stop', attempted=0, edits=0,
                     initial_w=None, actions=[], prefixes=[])
        decisions, candidates = extract(trace, b, r)
        self.assertEqual(decisions, [])
        self.assertEqual([q['step'] for q in candidates], [0,0,0,0])
        self.assertEqual([q['sha'] for q in candidates], [b['sha']]*4)


if __name__ == '__main__':
    unittest.main()
