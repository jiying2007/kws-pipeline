import unittest,sys
from pathlib import Path
import numpy as np
from vocab_migration import PHONES,expand,encode,inject_mass,conditional_old
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1324_sequence_bins'))
from sequence_mass_bins import partition
class Tests(unittest.TestCase):
 def test_map(self):
  old=('<blank>','AE','B','R');v=expand(old)
  self.assertEqual(len(v),40);self.assertEqual(v[:len(old)],old);self.assertEqual(encode(['AE1','B','NG'],v),[1,2,v.index('NG')])
  with self.assertRaises(ValueError):encode(['NG'],old)
  with self.assertRaises(ValueError):encode(['B1'],old)
  with self.assertRaises(ValueError):encode(['AE11'],old)
  with self.assertRaises(ValueError):encode(['<blank>'],old)
  with self.assertRaises(ValueError):expand(('<blank>','B','B'))
 def test_ctc_mass(self):
  old=np.random.default_rng(25).normal(size=(100,4))
  ref,foil=[1,2],[3,2];a=partition(old,ref,foil);p=inject_mass(old,36,.01);b=partition(p,ref,foil);c,logm=conditional_old(p.copy(),4)
  self.assertAlmostEqual(b['log_ref']-a['log_ref'],100*np.log(.99),places=10)
  self.assertAlmostEqual(b['conditional'],a['conditional'],places=11)
  self.assertAlmostEqual(partition(c,ref,foil)['ref'],a['ref'],places=12)
  self.assertAlmostEqual(np.exp(logm.sum()),.99**100,places=12)
 def test_no_blank_alias(self):
  old=('<blank>','B');new=expand(old);seq=encode(['B','NG','B'],new);self.assertEqual(len(set(seq)),2)
  p=np.full((3,40),-100.);p[np.arange(3),seq]=0.
  self.assertGreater(partition(p,seq,[1,1])['ref'],.999)
  self.assertLess(partition(p,seq,[1,1])['foil'],1e-20)
if __name__=='__main__':unittest.main()
