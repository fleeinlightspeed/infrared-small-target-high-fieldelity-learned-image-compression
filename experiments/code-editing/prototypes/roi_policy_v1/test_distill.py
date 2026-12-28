"""No data required. Check the full-feature branch, loss construction and checkpoint guards."""
import copy
import unittest

import torch

from labels import labels
from policy import ROIPolicy, Move, start
from train_bc import batch_loss, prefix_arrays, initial, validation


class DistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(1729)
        b=3
        roi=torch.zeros(b,1,256,256,dtype=torch.bool)
        roi[:,:,128:130,128:130]=True
        y=torch.randn(b,320,16,16)
        self.data={'y':y,'mu':.2*y,'sigma':.1+y.abs(),'roi':roi,
                   'image':torch.randint(0,256,(b,3,256,256),dtype=torch.uint8)}
        self.meta=[dict(moves=[[136,-1],[392,1],[25,-1]],stop=True),
                   dict(moves=[[44,1],[42,1]],stop=False),dict(moves=[],stop=True)]
        self.arr=prefix_arrays(self.meta,'cpu')
        self.model=ROIPolicy()

    def test_stop_disambiguation(self):
        path=[dict(position=14,delta=1),dict(position=16,delta=-1)]
        info=dict(reason='accepted',attempted=2,stopped=True,selected_earlier=False,
                  path_edits=2,planned=2)
        y=labels(info,path)
        self.assertEqual(y['moves'],[[14,1],[16,-1]])
        self.assertTrue(y['stop'])
        for diff in (dict(stopped=False),dict(attempted=1,selected_earlier=True),dict(planned=4)):
            self.assertFalse(labels(dict(info,**diff),path)['stop'])
        for why in ['quality','bytes']:
            ref=labels(dict(info,reason=why),path)
            self.assertFalse(ref['moves'] or ref['stop'])
        path=[dict(position=i,delta=1) for i in range(32)]
        self.assertFalse(labels(dict(info,planned=32,path_edits=32,attempted=32),path)['stop'])

    def test_training_on_full_state(self):
        # A small numerical check, no checkpoint is written.
        m=self.model
        orig=copy.deepcopy(self.data)
        loss,v=batch_loss(m,self.data,self.arr,[0,1,2],8)
        self.assertEqual(v[1].item(),7)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for module in (m.visual,m.latent,m.edit_map,m.symbol,m.route,m.cell):
            self.assertTrue(any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0 for p in module.parameters()))
        for k in self.data:self.assertTrue(self.data[k].equal(orig[k]))
        with torch.no_grad():
            ref=0.
            for i,meta in enumerate(self.meta):
                s=initial(m,self.data,[i])
                state=start(s)
                for j,(p,d) in enumerate(meta['moves']+([[-1,0]] if meta['stop'] else [])):
                    v=m.step(s,state,steps=8,forced=Move(torch.tensor([p]),torch.tensor([d])))
                    ref-=v.log_prob.item()
                    state=v.state
                    self.assertEqual(int((state.q!=s.q).sum()),min(j+1,len(meta['moves'])))
        self.assertAlmostEqual(ref/7,loss.item(),places=5)

    def test_no_future_move_and_no_stop_at_budget(self):
        a=copy.deepcopy(self.meta)
        a[0]['moves'][1]=[178,1]
        out0,v0=batch_loss(self.model,self.data,self.arr,[0,1,2],1)
        out1,v1=batch_loss(self.model,self.data,prefix_arrays(a,'cpu'),[0,1,2],1)
        self.assertTrue(out0.equal(out1))
        self.assertEqual(v0[1].item(),3)
        self.assertTrue(v0.equal(v1))
        metrics=validation(self.model,self.data,self.arr,3,8)
        self.assertEqual(metrics['moves'],5)
        self.assertEqual(metrics['decisions'],7)

    def test_repeated_coordinate_rejected(self):
        with self.assertRaises(AssertionError):
            prefix_arrays([dict(moves=[[42,1],[42,-1]],stop=False)],'cpu')


if __name__=='__main__':
    unittest.main(verbosity=2)
