import unittest
from explicit_ipa_bridge import map_explicit_ipa,syllabic_nasal_counterfactual
class ExplicitIpaBridgeTest(unittest.TestCase):
 def setUp(self):self.v={'<blank>':0,'h':1,'eɪ̯':2,'e':3,'ɪ':4,'ə':5,'n':6,'n̩':7,'ʌ':8}
 def test_multichar_explicit(self):
  x=map_explicit_ipa('hˈeɪ ən',self.v,{'eɪ':'eɪ̯'});self.assertEqual([a['native_id']for a in x],[1,2,5,6]);self.assertEqual(x[1]['source_symbol'],'eɪ')
 def test_no_phoneme_omission(self):
  with self.assertRaises(ValueError):map_explicit_ipa('hˈeɪ q',self.v,{'eɪ':'eɪ̯'})
  with self.assertRaises(ValueError):map_explicit_ipa('ə',self.v,{'ə':'<blank>'})
 def test_syllabic_not_admitted(self):
  a=[1,2,5,6];x=syllabic_nasal_counterfactual(a,5,6,7,-2);self.assertEqual(x,{'canonical':[1,2,5,6],'diagnostic_syllabic':[1,2,7],'diagnostic_vowel_deletion':[1,2,6]});self.assertEqual(a,[1,2,5,6])
  with self.assertRaises(ValueError):syllabic_nasal_counterfactual(a,8,6,7,-2)
