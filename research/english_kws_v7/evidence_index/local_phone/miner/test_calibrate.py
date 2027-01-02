import unittest,numpy as np
from calibrate import fit,logits
class Test(unittest.TestCase):
 def test_nonnegative_and_sparse(self):
  x=np.array([[-.2,-.1],[-.3,-.2],[-.5,-.3],[-.4,-2],[-1.,-1],[-.2,-3]])
  y=np.array([1,1,1,0,0,0]);w=np.ones(6)
  for separate in (False,True):
   c=fit(x,y,w,separate);self.assertGreaterEqual(c['a'],0);self.assertGreaterEqual(c['b'],0)
   if not separate:self.assertEqual(c['a'],c['b'])
   v=logits(x[:,0],x[:,1],c);upper=c['a']*x[:,0]+c['d']
   self.assertTrue((v<=upper+1e-12).all());self.assertGreater(v[:3].mean(),v[3:].mean())
   for cut in (-1,0,1):self.assertTrue(np.array_equal(v>=cut,np.where(upper>=cut,v,-1e6)>=cut))
if __name__=='__main__':unittest.main()
