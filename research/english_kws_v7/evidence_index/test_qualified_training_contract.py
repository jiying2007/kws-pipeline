import unittest,math
from qualified_training_contract import *
class Tests(unittest.TestCase):
 def test_read(self):
  d=pronunciation_inventory(['read R EH1 D','read(2) R IY1 D','read(3) R IY0 D'])
  self.assertEqual(len(d['read']),2);self.assertEqual(natural_label_state(d,'read'),'UNRESOLVED_VARIANT');self.assertEqual(natural_label_state(d,'read',['R','EH0','D']),'EXPLICIT_FEED')
  self.assertEqual(natural_label_state(d,'absent'),'UNKNOWN')
 def test_qualification(self):
  self.assertEqual([hard_ctc_weight(x,False)for x in ('intent','qualified','margin')],[1,0,0])
  self.assertEqual([hard_ctc_weight(x,True)for x in ('intent','qualified','margin')],[1,1,1])
 def test_floor(self):
  self.assertEqual(conservative_floor(-1,[-4,-2]),-1)
  self.assertGreater(conservative_floor(-3,[-2,-4]),-2)
  self.assertEqual(conservative_floor(-1,[-math.inf]),-1)
  with self.assertRaises(ValueError):conservative_floor(-1,[math.nan])
 def test_margin(self):
  self.assertAlmostEqual(normalized_margin(2.,2.),.2)
  self.assertEqual(normalized_margin(1.,2.),0.)
  self.assertGreater(normalized_margin(2.,1.),1.)
if __name__=='__main__':unittest.main()
