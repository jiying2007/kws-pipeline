import math,unittest
from event_calibration import calibrate,replay

def row(k,g,s):return k,g,s,[80*i for i in range(len(s))]

class EventCalibrationTests(unittest.TestCase):
 def test_per_group_not_pooled(self):
  dev=[row('p','positive',[4]),row('q','positive',[2]),row('one','near',[3]),row('b','background',[1])]+[row('c'+str(i),'open',[0])for i in range(40)]
  r=calibrate(dev,{'near':(1,20),'open':(1,20),'background':(0,1)})
  self.assertEqual((r['threshold'],r['positive_hits']),(4,1))
 def test_exact_budget_ties(self):
  dev=[row('p','positive',[2]),row('q','positive',[3])]+[row(str(i),'near',[2 if i<2 else 0])for i in range(20)]
  r=calibrate(dev,{'near':(1,20)})
  self.assertEqual(r['threshold'],3)
  self.assertEqual(r['bounds']['near']['allowed_affected'],1)
 def test_all_invalid_support(self):
  dev=[row('p','positive',[-math.inf]),row('q','near',[-math.inf])]
  self.assertEqual(calibrate(dev,{'near':(1,20)})['status'],'UNESTIMABLE')
  dev[0]=row('p','positive',[-2,-3]);self.assertEqual(calibrate(dev,{'near':(1,20)})['threshold'],-2)
 def test_rearm_and_suppression(self):
  self.assertEqual(replay([1,0,0,1,0,0,1],[0,1,2,3,4,5,8],1,2,5),[0,8])
  self.assertEqual(replay([1,0,1,1],[0,1,2,10],1,1,5),[0])
 def test_clock_and_score_fail_closed(self):
  for s,c in [([1,2],[1,1]),([math.nan],[1]),([math.inf],[1]),([1],[1.0]),([],[])]:
   with self.assertRaises(ValueError):replay(s,c,0,1,0)
 def test_registration_required(self):
  for d in [[row('p','positive',[1])],[row('p','positive',[1]),row('p','near',[0])],[row('p','positive',[1]),row('q','unknown',[0])]]:
   with self.assertRaises(ValueError):calibrate(d,{'near':(1,20)})
 def test_exact_positive_peak(self):
  r=calibrate([row('p','positive',[.4]),row('q','positive',[.6]),row('n','near',[.2])],{'near':(0,1)})
  self.assertEqual(r['threshold'],.4);self.assertEqual(r['positive_hits'],2)
