import unittest,numpy as np
from mark_contract import fit_offsets,paired_windows
class T(unittest.TestCase):
 def test_dev_only(self):
  rows=[dict(part='dev',condition='clean',qualified=True,source='kitten-a',peer=200,mid=300),dict(part='confirm',condition='clean',qualified=True,source='kitten-b',peer=0,mid=10000),dict(part='dev',condition='noise',qualified=True,source='kitten-a',peer=1000,mid=0)]
  self.assertEqual(fit_offsets(rows),({'kitten':-100},{'kitten':1}))
 def test_prefix(self):
  a=np.arange(4000,dtype=np.float32)/4000;b=a.copy();b[2960:]=100
  x,c=paired_windows(a,2000,1700);y,d=paired_windows(b,2000,1700)
  self.assertEqual(c,d);self.assertEqual(c,2960)
  for m,n in zip(x,y):np.testing.assert_array_equal(m,n)
 def test_zero(self):
  a,c=paired_windows(np.zeros(4000),2000,1800);self.assertTrue(all(np.count_nonzero(x)==0 for x in a))
  with self.assertRaises(ValueError):paired_windows(np.zeros(4000),20,10)
if __name__=='__main__':unittest.main()
