import unittest
import numpy as np
from historical_acceptance_review import screen_index,dev_clip_threshold
class HistoricalAcceptanceReviewTests(unittest.TestCase):
 def test_ties_do_not_split(self):
  x=np.array([8,8,7,6,1],float);t=dev_clip_threshold(x,.2);self.assertEqual(t,8);self.assertEqual(sum(x>t),0)
 def test_dev_only_limit(self):
  x=np.arange(64);t=dev_clip_threshold(x,.05);self.assertEqual(sum(x>t),3)
 def test_no_wrong_winner(self):
  self.assertEqual(dev_clip_threshold([-np.inf]*12,.05),-np.inf)
 def test_invalid(self):
  for a,b in [([],0),([1,np.nan],.05),([1,np.inf],.05),([1],1)]:
   with self.assertRaises(ValueError):dev_clip_threshold(a,b)
 def test_index_no_promotion(self):
  r=dict(id="V1",title="同音词 阈值",scope="EXPOSED_DEVELOPMENT",decision="REJECTED",observations=["0 false"],next_step="复验")
  q=screen_index({"records":[r]})
  self.assertFalse(q["promotion_allowed"]);self.assertEqual(q["markers"]["homophone"]["REJECTED"],1);self.assertEqual(r["decision"],"REJECTED");self.assertIn("strict_zero",q["records"][0]["tags"])
  with self.assertRaises(ValueError):screen_index({"records":[r,r]})
if __name__=="__main__":unittest.main()
