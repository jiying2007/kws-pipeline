import unittest,numpy as np
from phonetic_label_diagnostic import explicit_symbol_id,replace_reference_position,alignment_nulls
class PhoneticLabelDiagnosticTest(unittest.TestCase):
 def test_exact_ipa(self):
  self.assertEqual(explicit_symbol_id({11:'ʌ',24:'ə'},'ə'),24)
  for inv in ({11:'ʌ'},{11:'ə',24:'ə'}):
   with self.assertRaises(ValueError):explicit_symbol_id(inv,'ə')
 def test_no_mutation(self):
  a=[[3,11,25]];self.assertEqual(replace_reference_position(a,-2,11,24),[[3,24,25]]);self.assertEqual(a,[[3,11,25]])
  with self.assertRaises(ValueError):replace_reference_position(a,-2,24,11)
 def test_alignment_null(self):
  for n,expected in [(4,np.log(7/15)),(8,np.log(462/210))]:
   r=alignment_nulls(np.zeros((n,4)),[[1,2,3]],1)
   self.assertAlmostEqual(r['uniform'],expected,places=8);self.assertAlmostEqual(r['observed'],r['blank_matched'],places=8)
  p=np.zeros((8,4));p[:,0]=np.log(.85);p[:,1:]=np.log(.05)
  self.assertAlmostEqual(alignment_nulls(p,[[1,2,3]],1)['blank_matched'],-2.118381,places=6)
 def test_explicit_vowel_order(self):
  from phonetic_label_diagnostic import explicit_vowel_paths
  p=[[3,11,25,11,70]];v={11:'ʌ',24:'ə'}
  self.assertEqual(explicit_vowel_paths(p,['ʌ','ə'],v,11),[[3,11,25,24,70]])
  self.assertEqual(p,[[3,11,25,11,70]])
  with self.assertRaises(ValueError):explicit_vowel_paths(p,['ə'],v,11)
