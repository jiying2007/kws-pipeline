import unittest,numpy as np
from continuous_pcen import PCEN,mel_energy,logmel,complete_rows
class Test(unittest.TestCase):
 def test_chunks(self):
  a=np.random.default_rng(1).uniform(0,1e8,(80,80));p=PCEN();x=p.push(a);q=PCEN();y=np.concatenate([q.push(a[:11]),q.push(a[11:35]),q.push(a[35:])]);np.testing.assert_array_equal(x,y)
 def test_reset(self):
  a=np.ones((51,80))*32768.**2;a[-1]*=32;p=PCEN().push(a)[-1];q=PCEN().push(a[-1:])[0]
  np.testing.assert_allclose(p,3.0843,atol=.001);np.testing.assert_allclose(q,.3384,atol=.001)
 def test_prefix(self):
  pcm=np.random.default_rng(2).integers(-1000,1000,16000,dtype=np.int16);a=mel_energy(pcm);b=mel_energy(pcm[:8000]);np.testing.assert_allclose(a[:len(b)],b,rtol=1e-12,atol=1e-6);np.testing.assert_allclose(PCEN().push(a)[:len(b)],PCEN().push(b),rtol=1e-6)
 def test_support(self):
  s=complete_rows(333,3400);self.assertEqual(s.start,3);self.assertEqual(s.stop,19)
 def test_invalid(self):
  with self.assertRaises(ValueError):PCEN().push(np.full((1,80),-1.))
if __name__=='__main__':unittest.main()
