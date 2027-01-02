import unittest,numpy as np,torch
from hard_bank import scores,mine
from bottleneck import numpy_path
from margin_loss import loss_for_segments
class Tests(unittest.TestCase):
 def test_bank(self):
  r=np.random.default_rng(1365);e=r.normal(size=(30,39));qs=sorted({tuple(x)for x in r.integers(0,39,(12,3))});z=scores(e,qs);np.testing.assert_allclose(z,np.stack([numpy_path(e,q)for q in qs]),atol=1e-11)
  mask=np.arange(len(e))%4==0;w,c,v=mine(e,qs,mask);want=sorted([(float(np.max(z[i,mask])),q)for i,q in enumerate(qs)],key=lambda x:(-x[0],x[1]))[:2];self.assertEqual(w,[q for s,q in want]);np.testing.assert_allclose(v,[s for s,q in want]);self.assertEqual(c,z.size)
 def test_margin_direction(self):
  e=torch.zeros(2,9,39,requires_grad=True);m=np.zeros(9,bool);m[2:5]=True
  a=[[(m,1,2,True)],[(m,2,1,True)]]
  v,*_=loss_for_segments(e,a);v.backward();g=e.grad.numpy();self.assertTrue((g[0,2:5,1]<0).all()and(g[0,2:5,2]>0).all());self.assertTrue((g[1,2:5,2]<0).all()and(g[1,2:5,1]>0).all());self.assertTrue(np.all(g[:,0,:]==0))
 def test_no_ambiguous(self):
  e=torch.zeros(1,8,39,requires_grad=True);a=[[(np.zeros(8,bool),1,2,True)]];v,*_=loss_for_segments(e,a);v.backward();self.assertTrue(torch.all(e.grad==0))
if __name__=='__main__': unittest.main()
