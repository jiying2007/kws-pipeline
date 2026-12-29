import unittest
from ipa_arpabet_lattice import evaluate
class IpaArpabetTests(unittest.TestCase):
 def test_ambiguity(self):
  a=evaluate('tʃ',['CH']);self.assertTrue(a['exact']);self.assertFalse(a['unique_exact'])
  self.assertTrue(evaluate('tʃ',['T','SH'])['exact'])
 def test_unmapped(self):
  self.assertEqual(evaluate('ʔ',['T'])['errors'],1)
 def test_flap_not_identity(self):
  self.assertFalse(evaluate('ɾ',['T'])['exact']);self.assertTrue(evaluate('ɾ',['T'],True)['exact']);self.assertFalse(evaluate('ɾ',['T'],True)['unique_exact'])
 def test_contrast(self):
  for a,b in [('v','B'),('ɹ','M'),('s','Z'),('ɛ','AE')]:self.assertFalse(evaluate(a,[b])['exact'])
 def test_deletion(self):
  self.assertEqual(evaluate('bɑ',['B','AA','T'])['errors'],1)
if __name__=='__main__':unittest.main()
