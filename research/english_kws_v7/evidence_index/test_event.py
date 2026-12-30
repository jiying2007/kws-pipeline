import unittest,numpy as np,torch
from event_risk import event_evidence,event_loss
from event_noise import variants
class Test(unittest.TestCase):
 def test_gate(self):
  for p,t in [([-.6,-1.,-2.],-.8),([-.9,-1.,-2.],-.8),([-.6,-.5,-2.],-.8)]:
   v=torch.tensor(p);literal=(p[0]>=t and p[0]>max(p[1:]));self.assertEqual(bool(event_evidence(v,t)>0),literal)
 def test_gradients(self):
  for pos in (False,True):
   v=torch.tensor([-.6,-1.,-2.],requires_grad=True);x=event_loss(v,-.8,pos);x.backward();self.assertEqual(bool(v.grad[0]<0),pos)
 def test_competition_gate(self):
  v=torch.tensor([-.7,-.6,-2.],requires_grad=True);event_loss(v,-.8,True).backward();self.assertGreater(float(v.grad[1]),0)
 def test_noise_deterministic(self):
  x=np.rint(2000*np.sin(np.arange(1600)*.1)).astype(np.int16);a,r=variants(x,100,1400,22);b,_=variants(x,100,1400,22);c,_=variants(x,100,1400,23)
  self.assertTrue(all(np.array_equal(a[k],b[k])for k in a));self.assertFalse(np.array_equal(a['noise1'],c['noise1']))
  for k,s in [('noise1',10),('noise2',15)]:
   u=a['clean'][100:1400].astype(float);n=a[k][100:1400].astype(float)-u;self.assertAlmostEqual(20*np.log10(np.linalg.norm(u)/np.linalg.norm(n)),s,places=1)
 def test_no_clipping(self):
  x=np.rint(32000*np.sin(np.arange(1600)*.1)).astype(np.int16);a,_=variants(x,100,1400,22,True);self.assertTrue(all(np.max(np.abs(v.astype(float)))<=32760 for v in a.values()))
if __name__=='__main__':unittest.main()
