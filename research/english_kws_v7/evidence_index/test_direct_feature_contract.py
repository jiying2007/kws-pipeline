import unittest
import numpy as np
from direct_feature_contract import anchor,peak2,score,threshold,summarize
class DirectFeatureTests(unittest.TestCase):
 def test_peak_two(self):
  self.assertEqual(peak2([0,1,0]),.5)
  with self.assertRaises(ValueError):peak2([1])
 def test_groups_and_silent_confusion(self):
  x=np.zeros((12,22));x[:,0]=1;x[:,9]=1;x[:,12]=1;x[:,15]=1;x[:,20]=1
  p=np.zeros((12,43))
  self.assertEqual(score(x,p,10,'VD',{'V':35})['direct'],0)
  x[:,0]=0;x[:,4]=1;x[:,20]=0;x[:,21]=1
  self.assertEqual(score(x,p,10,'VD',{'V':35})['direct'],1)
  x[:,15]=.5
  with self.assertRaises(ValueError):score(x,p,10,'VD',{'V':35})
 def test_anchor_shape(self):
  x=np.zeros((10,5))
  self.assertIsNotNone(anchor(x,[(1,2,3),(1,3)]))
  self.assertIsNotNone(anchor(x,[(1,2,3),(1,4,3)]))
  with self.assertRaises(ValueError):anchor(x,[(1,2),(1,3)])
 def test_cal_threshold(self):
  t=threshold([.8,.9],[.1,.2]);self.assertTrue(.2<t<.8)
  t=threshold([.5],[.5]);self.assertGreater(t,.5)
  with self.assertRaises(ValueError):threshold([], [1])
 def test_unknown_not_passed(self):
  R=[dict(source='x',group=1,role=0,contrast='VD',conditional=True,scorable=False),dict(source='x',group=1,role=1,contrast='VD',conditional=False,scorable=True,full={'direct':0,'baseline':0},prefix={'direct':0,'baseline':0})]
  T={c:{m+'|'+v:.5 for m in ('direct','baseline')for v in ('full','prefix')}for c in ('MR','VD')}
  d=summarize(R,T)['VD']['direct|prefix'];self.assertEqual(d['pos'],[0,1]);self.assertEqual(d['paired'],[0,1]);self.assertEqual(d['unknown'],1)
if __name__=='__main__':unittest.main()
