import unittest,math,numpy as np
from audit import slope,eligibility,pick_global
class Test(unittest.TestCase):
 def test_slope(self):
  self.assertAlmostEqual(slope(math.log(.2)),.955423716,places=7)
  self.assertAlmostEqual(slope(math.log(.03795366)),.001,places=7)
 def test_geometry(self):
  l=dict(begin=2000,end=5000,pre_clear=True,post_clear=True,bank=[('foil',[2,3])]);own=[1,3];expected=[5,1,3,6]
  self.assertEqual(eligibility([2,3],l,own,expected,100,1000,0,8000),'foil')
  self.assertEqual(eligibility([4,3],l,own,expected,100,1000,0,8000),'query_missing')
  self.assertEqual(eligibility([3,6],l,own,expected,100,1000,0,8000),'label_uncertain')
  self.assertEqual(eligibility(own,l,own,expected,100,720,0,8000),'pre')
  self.assertEqual(eligibility(own,l,own,expected,6280,8000,0,8000),'post')
  self.assertEqual(eligibility(own,l,own,expected,100,4000,0,8000),'own_timing_uncertain')
  self.assertEqual(eligibility(own,l,own,expected,-1,500,0,8000),'cross_or_gap')
 def test_pick(self):
  ends=np.array([8,12,16,20]);raw=np.array([-1.,-2,-1.,-1.]);bin=np.array([0,0,1,0]);score=np.array([-1.,-2.,-1.,-1.]);l=dict(begin=2000,end=2400)
  self.assertEqual(pick_global(ends,raw,bin,score,[1,2], 'foil',l,0,3200),(0,0))
  self.assertEqual(pick_global(ends,raw,bin,score,[1,2], 'foil',l,640,3200),(2,1))
  self.assertIsNone(pick_global(ends,raw,bin,score,[1,2], 'post',l,0,3200))
if __name__=='__main__':unittest.main()
