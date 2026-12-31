import unittest
from piper_contract import phoneme_ids
from metrics import evidence
class Contract(unittest.TestCase):
 def setUp(self):self.m={'^':[1],'_':[0],'$':[2],'v':[3],'b':[4],'.':[5]}
 def test_bos_pad(self):
  self.assertEqual(phoneme_ids('v.',self.m),[1,0,3,0,5,0,2])
  self.assertEqual(phoneme_ids('v.',self.m,bos_pad=False),[1,3,0,5,0,2])
 def test_unknown(self):
  for s in ('z','^','_','$'):
   with self.assertRaises(ValueError):phoneme_ids(s,self.m)
 def test_map(self):
  self.m['$']=[0]
  with self.assertRaises(ValueError):phoneme_ids('v',self.m)
 def test_exact(self):
  self.assertTrue(evidence('Say vote now!','say vote now','say boat now')['body_correct'])
 def test_no_contains(self):
  for x in ['vote','please vote say vote now','say boat vote now']:
   self.assertFalse(evidence(x,'say vote now','say boat now')['body_correct'])
 def test_wrong(self):
  self.assertTrue(evidence('say boat now','say vote now','say boat now')['body_foil'])
if __name__=='__main__':unittest.main()
