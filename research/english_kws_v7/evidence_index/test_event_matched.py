import unittest, math
from event_calibration import calibrate,calibrate_matched,replay
class T(unittest.TestCase):
 def test_peak_early(self):
  d=[('p','positive',[.9,0,.8],[0,8000,16000]),('n','near',[.1],[0])]
  self.assertEqual(calibrate(d,{'near':(0,1)})['threshold'],.9)
  r=calibrate_matched(d,{'near':(0,1)},{'p':16000},1,16000)
  self.assertEqual((r['matched'],r['extra'],r['threshold']), (1,1,.8))
 def test_cooldown_cannot_be_ignored(self):
  d=[('p','positive',[.9,0,.8],[0,8000,15999]),('n','near',[.1],[0])]
  r=calibrate_matched(d,{'near':(0,1)},{'p':15999},1,16000)
  self.assertEqual(r['matched'],0)
 def test_above_early_can_improve(self):
  d=[('p','positive',[.7,0,.8],[0,8000,16000]),('n','near',[.1],[0])]
  r=calibrate_matched(d,{'near':(0,1)},{'p':16000},1,16000)
  self.assertEqual((r['matched'],r['extra'],r['threshold']),(1,0,.8))
 def test_group_bound(self):
  d=[('p','positive',[.8],[16000]),('n','near',[.9],[0])]
  r=calibrate_matched(d,{'near':(0,1)},{'p':16000},1,16000)
  self.assertEqual(r['matched'],0)
 def test_missing_end(self):
  with self.assertRaises(ValueError):calibrate_matched([('p','positive',[1],[0]),('n','near',[0],[0])],{'near':(0,1)},{},1,0)
