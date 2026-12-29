import unittest
from qualification_contract import *
class T(unittest.TestCase):
 def test_both(self):self.assertEqual(qualify([(1,0,'A',True),(1,0,'B',True)]),{(1,0):True})
 def test_unknown(self):self.assertEqual(qualify([(1,0,'A',True),(1,0,'B',False)]),{(1,0):False})
 def test_bad(self):
  for r in [[],[(1,0,'A',True)],[(1,0,'A',True),(1,0,'A',True)]]:
   with self.assertRaises(ValueError):qualify(r)
 def test_weight(self):self.assertEqual((effective_weight('intent',False),effective_weight('qualified',False),effective_weight('qualified',True)),(1.,0.,1.))
if __name__=='__main__':unittest.main()
