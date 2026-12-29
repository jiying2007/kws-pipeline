import unittest,numpy as np
from raw_mel_ring import RawMelRing
class RingTests(unittest.TestCase):
 def test_exact_history(self):
  x=np.random.default_rng(1252).normal(size=(1,1,100,32)).astype(np.float32)*50
  r=RawMelRing(x[:,:,:76])
  for n in range(76,101,2):
   if n>76:r.append(x[:,:,n-2:n])
   a=x[:,:,n-76:n];t=a[:,:,-24:]
   self.assertTrue(np.array_equal(r.rows,a))
   self.assertTrue(np.array_equal(r.clip(True),np.maximum(t,a.max()-80)))
   self.assertTrue(np.array_equal(r.clip(False),np.maximum(t,t.max()-80)))
 def test_history_not_local(self):
  a=np.full((1,1,76,32),-100,dtype=np.float32);a[:,:,0]=0;r=RawMelRing(a)
  self.assertEqual(r.clip(True).min(),-80);self.assertEqual(r.clip(False).min(),-100)
  r.append(np.full((1,1,2,32),-100,dtype=np.float32));self.assertEqual(r.clip(True).min(),-100)
 def test_invalid(self):
  with self.assertRaises(ValueError):RawMelRing(np.zeros((76,32)))
  r=RawMelRing(np.zeros((1,1,76,32)))
  with self.assertRaises(ValueError):r.append(np.zeros((1,1,3,32)))
if __name__=='__main__':unittest.main()
