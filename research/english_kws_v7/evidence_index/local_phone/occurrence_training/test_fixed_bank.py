import unittest,numpy as np
from callback_fixed_bank import events
class Test(unittest.TestCase):
 def test_normalized_arbitration(self):
  q=(0,1);r=(1,2);w=np.array([[0,10]])
  out=events({q:(w,np.array([.8])),r:(w,np.array([.3]))},{q:.6,r:.1})
  self.assertEqual(out[0][0],r)
 def test_rearm(self):
  q=(0,1);w=np.array([[0,10],[5,10],[10,10],[15,10],[20,10],[25,10]])
  e=events({q:(w,np.array([.9,.8,.1,.1,.95,.9]))},{q:.5});self.assertEqual([r[2]for r in e],[10,30])
if __name__=='__main__':unittest.main()
