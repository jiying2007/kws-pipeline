import unittest,numpy as np
from evaluate import callback,metrics
class Test(unittest.TestCase):
 def test_strict(self):
  truth=[[0,1000,2000,True],[1,3000,4000,False]];ev=[(0,1900,1),(0,2100,1),(0,2500,1),(1,5400,1)]
  c,l,s,f=metrics(ev,truth);self.assertEqual(c['strict_match'],2);self.assertEqual(c['early_collar'],1);self.assertEqual(c['duplicate'],1);self.assertEqual(c['end_uncertain_match'],2);self.assertEqual(c['symmetric_match'],2);self.assertEqual(c['strict_first_match'],1);self.assertEqual(c['first_early'],1)
 def test_rearm(self):
  rows=[{'end':i*5120}for i in range(6)];z=np.array([[1.,0],[1,0],[-1,-1],[-1,-1],[2,1],[2,1]])
  self.assertEqual([r[0]for r in callback(z,rows,np.array([.5,.5]))],[0,0,1])
 def test_physical_prefix(self):
  from fixed_features import crop,WINDOW
  y=np.arange(40000,dtype=np.int16);end=30000;self.assertEqual(len(crop(y,end)),WINDOW);np.testing.assert_array_equal(crop(y,end),crop(y[:end],end));np.testing.assert_array_equal(crop(y,end),crop(np.r_[y[:end],np.zeros(1000,np.int16)],end))
if __name__=='__main__':unittest.main()
