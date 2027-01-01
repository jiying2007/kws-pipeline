import unittest
import numpy as np
from mask import taper,mask_for,common_relief
class Tests(unittest.TestCase):
 def test_exact_energy_and_support(self):
  u=np.random.default_rng(1334).normal(size=4096);a,b,meta=common_relief(u,(100,1000),(2000,2900))
  self.assertTrue(np.array_equal(a[:100],u[:100]));self.assertTrue(np.array_equal(a[1000:],u[1000:]));self.assertTrue(np.array_equal(b[:2000],u[:2000]));self.assertAlmostEqual(np.sum(u*u-a*a),np.sum(u*u-b*b),places=9)
 def test_asymmetric_energy(self):
  u=np.ones(4000);u[2000:3000]*=.1;a,b,m=common_relief(u,(0,1000),(2000,3000));self.assertLess(m['tail_alpha'],m['sham_alpha']);self.assertAlmostEqual(np.sum(u*u-a*a),np.sum(u*u-b*b),places=8)
 def test_overlap_rejected(self):
  with self.assertRaises(ValueError):common_relief(np.ones(3000),(0,1000),(500,1500))
 def test_taper(self):
  w=taper(1200);self.assertEqual(w[0],0);self.assertEqual(w[-1],0);self.assertEqual(w[600],1);self.assertTrue(np.array_equal(w,w[::-1]))
if __name__=='__main__':unittest.main()
