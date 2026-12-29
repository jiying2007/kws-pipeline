import unittest
from ipa_contract import canonical_ipa,target_ipa,edit
class IpaContractTests(unittest.TestCase):
 def test_rhotic(self):
  self.assertEqual(canonical_ipa('▁ˈɚː',True),'ə˞');self.assertNotEqual(canonical_ipa('ɹ',True),canonical_ipa('r',True))
 def test_physical_distinctness(self):
  for a,b in [('v','b'),('ɹ','m'),('s','z'),('ɛ','æ'),('t','d')]:self.assertNotEqual(canonical_ipa(a,True),canonical_ipa(b,True))
 def test_stress(self):
  self.assertEqual(target_ipa(['AH0','AH1','ER0'],{'AH':'ʌ','ER':'ɜː'}),'əʌə˞')
  self.assertEqual(edit('ɹ','m'),1)
if __name__=='__main__':unittest.main()
