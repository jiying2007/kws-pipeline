import unittest
import numpy as np
from eval_stage import pool_scan
from interval import normalized
class Test(unittest.TestCase):
 def test_scan_math(self):
  from ordered import position_odds
  rng=np.random.default_rng(5);z=rng.uniform(.1,1,(68,40));z/=z.sum(1,keepdims=True);z=np.log(z);ends=np.arange(8,69,4);q=[1,2,3,1];flags=pool_scan(z,q,ends)
  for j,e in enumerate(ends):
   x=position_odds(z[max(0,e-48):e],q);s,_=normalized(x,np.ones_like(x,bool))
   self.assertEqual(bool(flags[j]),s>0)
 def test_positive_and_negative(self):
  q=[1,2,3];p=np.full((48,40),1e-6)
  for i,v in enumerate(q):p[i*16:(i+1)*16,v]=1-39e-6
  p/=p.sum(1,keepdims=True)
  self.assertTrue(pool_scan(np.log(p),q,np.array([48]))[0])
  self.assertFalse(pool_scan(np.log(p),q[::-1],np.array([48]))[0])
if __name__=='__main__':unittest.main()
