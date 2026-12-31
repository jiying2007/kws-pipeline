import unittest,numpy as np
from masking import plan_pair,attenuate
from metrics import evidence,free_word_spans,located
class Tests(unittest.TestCase):
 def test_shared_mask(self):
  q=plan_pair([[12000,13500],[11800,14000]],20000)
  self.assertEqual(q['body'],[11160,14640]);self.assertEqual(q['sham'][1]-q['sham'][0],3480)
  self.assertLess(q['sham'][1],q['body'][0])
 def test_insufficient(self):
  self.assertIsNone(plan_pair([[4000,7000],[4200,7200]],15000)['sham'])
 def test_attenuation(self):
  x=np.ones(10000);y=attenuate(x,[2000,3000]);self.assertEqual(y[2000],1);self.assertEqual(y[2500],0);self.assertTrue(np.array_equal(y[:2000],x[:2000]));self.assertTrue(np.array_equal(y[3000:],x[3000:]))
 def test_no_containment_credit(self):
  q=evidence('very','please say the word very now','please say the word berry now');self.assertTrue(q['unique_body']);self.assertFalse(q['body_correct'])
 def test_unique_foil(self):
  q=evidence('please say the word berry now','please say the word very now','please say the word berry now');self.assertTrue(q['body_foil']);self.assertFalse(q['unique_body'])
 def test_free_ctc_support(self):
  d=free_word_spans([0,1,1,2,0,3,4,0],{0:'<pad>',1:'R',2:'A',3:'Y',4:'|'},0)
  self.assertEqual(d,[dict(word='ray',start=320,end=2000)])
  self.assertTrue(located(d,'ray',[300,2000]));self.assertFalse(located(d,'ray',[4000,5000]))
if __name__=='__main__':unittest.main()
