import unittest,numpy as np,torch
from joint import Joint,query,state
from eval import first_run
from stream_eval import runs,match
from train import batch
class Tests(unittest.TestCase):
    def test_states(self):
        self.assertEqual([state(r,o,False)for o in (0,1)for r in (0,1)],[0,1,2,3])
        self.assertEqual(state(0,1,True),4);self.assertEqual(state(1,1,True),4)
    def test_order(self):
        self.assertFalse(np.array_equal(query(['K','AE1','T'],['S'],0),query(['T','AE1','K'],['S'],0)))
        self.assertFalse(np.array_equal(query(['K','AE1','T'],['S'],0),query(['K','AE1','T','S'],['S'],1)))
    def test_causal(self):
        torch.set_num_threads(1);torch.manual_seed(22);m=Joint().eval();x=torch.randn(2,217,40);q=torch.randn(2,3,m.q[0].in_features)
        with torch.inference_mode():
            y=m(x,q)
            for n in [1,31,96,151]:
                torch.testing.assert_close(m(x[:,:n],q),y[:,:,:n],rtol=1e-5,atol=5e-6)
            torch.testing.assert_close(m(x,q[:,:1]),y[:,:1],rtol=1e-5,atol=5e-6)
    def test_first(self):
        self.assertIsNone(first_run([-1,0,0,-1]));self.assertEqual(first_run([-1,0,0,0,0]),640)
    def test_warm_accounting(self):
        self.assertEqual(runs([0,0,0,-1,0,0,0]),[480,1120])
        z=match([(1000,0),(2000,0),(2100,0),(2000,1)],[(800,1600,0)])
        self.assertEqual((z['hits'],z['duplicate'],z['early'],z['other_false']),(1,1,1,1))
    def test_mask(self):
        q=query(['K','AE1','T'],['S'],0).tolist();D={'families':{'a':{'queries':[q,q]},'b':{'queries':[q,q]}},'rows':[{'key':str(i),'frames':100,'family':'a','role':i,'onset':i,'ambiguous':bool(i),'span':[3200,6400]}for i in (0,1)]}
        _,_,p,n,a=batch(D,{'0':np.zeros((100,40),np.float32),'1':np.zeros((100,40),np.float32)},[(0,'b',0),(1,'b',1)])
        self.assertTrue(p[0,0].any());self.assertFalse(p[1].any());self.assertTrue(n[:,2].all());self.assertFalse(n[1,1,40]);self.assertEqual(a[:,1].tolist(),[0,4])
if __name__=='__main__':unittest.main()
