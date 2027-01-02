import unittest,numpy as np
from callback import events,metrics
class Test(unittest.TestCase):
 def test_rearm(self):
  q=(0,1);w=np.array([[0,10],[5,10],[10,10],[15,10],[20,10],[25,10]])
  z=np.array([.9,.8,.1,.1,.95,.9]);e=events({q:(w,z)},.5);self.assertEqual([r[2]for r in e],[10,30])
 def test_partition(self):
  q=(0,1);r=(1,2);truth=[(q,10.,20.,2560.)];ev=[(q,10,20,.9),(q,10,21,.9),(q,12,31,.9),(r,10,20,.9),(q,40,50,.9)]
  c,lat=metrics(ev,truth);self.assertEqual(c['matched'],1);self.assertEqual(c['duplicate'],1);self.assertEqual(c['same_query_overlap_offtime'],1);self.assertEqual(c['wrong_query_overlap'],1);self.assertEqual(c['nominal_absent'],1);self.assertEqual(len(lat),1)
if __name__=='__main__':unittest.main()
