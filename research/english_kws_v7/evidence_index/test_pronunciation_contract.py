import unittest
from pronunciation_contract import variants_from_cmudict,judge
class T(unittest.TestCase):
 def test_unsupported_hidden_variant(self):
  x=variants_from_cmudict(['word W ER1 D','word(2) W UH1 R D'])
  a=judge('word',['W','ER','D'],x,{'W','ER','D','R'})
  self.assertEqual(a['state'],'AMBIGUOUS');self.assertEqual(a['supported_variants'],1);self.assertEqual(a['full_variants'],2)
 def test_stress_only(self):
  x=variants_from_cmudict(['test T EH1 S T','test(2) T EH2 S T'])
  a=judge('test',['T','EH','S','T'],x,{'T','EH','S'})
  self.assertEqual(a['state'],'UNIQUE_SUPPORTED');self.assertEqual(a['stress_variants'],2)
 def test_mismatch(self):
  x=variants_from_cmudict(['test T EH1 S T'])
  self.assertEqual(judge('test',['T'],x,{'T','EH','S'})['state'],'REFERENCE_MISMATCH')
  self.assertEqual(judge('test',['T'],x,{'T'})['state'],'UNSUPPORTED')
if __name__=='__main__':unittest.main()
