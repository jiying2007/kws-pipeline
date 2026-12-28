import unittest
from compute_token_bucket import SampleBucket
class ComputeTokenBucketTests(unittest.TestCase):
 def test_bound(self):
  b=SampleBucket(30720)
  for k in range(1000):
   b.step(True,30720 if k%2 else 15360)
   self.assertLessEqual(b.spent*100,b.ticks*30720*35)
   self.assertGreaterEqual(b.credit,0)
 def test_no_future(self):
  x=[False,False,True,True,True,True];a=SampleBucket(10,1,2);z=[a.step(v,10)for v in x]
  b=SampleBucket(10,1,2);self.assertEqual(z[:4],[b.step(v,10)for v in x[:4]])
 def test_reject(self):
  with self.assertRaises(ValueError):SampleBucket(0)
  with self.assertRaises(ValueError):SampleBucket(10).step(True,11)
if __name__=='__main__':unittest.main()
