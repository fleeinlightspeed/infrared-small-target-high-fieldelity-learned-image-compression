"""Check that hints clamp only the requested parts of each action."""
import unittest
import torch

from conditional import diagnose, metric
from address_check import force_count
from feedback_check import predict
from policy import Inputs, ROIPolicy
from teacher_hints import guided


class GuidedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1729)
        torch.set_num_threads(2)
        self.net = ROIPolicy().eval()
        with torch.no_grad():
            self.net.route.weight.zero_()
            self.net.route.bias.copy_(torch.tensor([0.,10.,0.]))
        roi = torch.zeros(1,1,256,256,dtype=torch.bool)
        roi[:,:,100:105,137:142] = True
        y = torch.randn(1,320,16,16)
        self.data = dict(image=torch.randint(0,256,(1,3,256,256),dtype=torch.uint8),
                         roi=roi,y=y,mu=y*.1,sigma=y.abs()+.1)
        self.inp = Inputs(self.data['image'].float()/255.,roi,y,y.round(),self.data['mu'],self.data['sigma'])

    def test_recover_free_sequence(self):
        q, acts = self.net.rollout(self.inp,32)
        path = [[int(t.index),int(t.delta)] for t in acts]
        self.assertEqual((q!=self.inp.q).sum(),32)
        cells = [p%256 for p,_ in path]
        self.assertEqual(path,force_count(self.net,self.inp,32))
        self.assertEqual(path,force_count(self.net,self.inp,32,[p//256 for p,_ in path]))
        self.assertEqual(path,guided(self.net,self.inp,cells))
        self.assertEqual(path,guided(self.net,self.inp,cells,[p//256 for p,_ in path]))
        ref = [dict(name='synthetic',moves=path,stop=False)]
        checks = metric(diagnose(self.net,self.data,ref,[0]))
        for key in ('joint_at_true_cell','cell','channel_at_true_cell','sign_at_true_symbol','exact'):
            self.assertEqual(checks[key],32)
        observed = predict(self.net,self.data,[0],32)
        silent = predict(self.net,self.data,[0],32,silence=True)
        self.assertEqual(observed[0].tolist(),path)
        self.assertTrue(observed[:,0].equal(silent[:,0]))

    def test_only_requested_addresses(self):
        fixed = force_count(self.net,self.inp,32,[117]*32)
        self.assertEqual({p//256 for p,_ in fixed},{117})
        self.assertEqual(len(set(p for p,_ in fixed)),32)
        actions = guided(self.net,self.inp,[14]*32)
        self.assertEqual(len(set(p for p,_ in actions)),32)
        self.assertEqual({p%256 for p,_ in actions},{14})
        forced = guided(self.net,self.inp,[14]*32,list(range(32)))
        self.assertEqual([p//256 for p,_ in forced],list(range(32)))
        self.assertEqual([p%256 for p,_ in forced],[14]*32)
        self.assertEqual(guided(self.net,self.inp,[]),[])


if __name__ == '__main__':
    unittest.main()
