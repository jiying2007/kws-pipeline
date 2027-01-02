import unittest,itertools,numpy as np
from feasible import *
class Tests(unittest.TestCase):
 def test_flat_tie(self):
  e=np.ones((12,39));q=[1,2,3]
  self.assertEqual(score(e,q),1.);self.assertEqual(score(e,q,[3]*3),1.)
  a=feasible(e,q,1.);self.assertEqual(a['paths'],84);self.assertFalse(a['forced_short'])
  self.assertEqual(sum(sum(d)<=12 for d in itertools.product(range(3,19),repeat=3)),20)
 def test_forced(self):
  e=np.full((10,39),-10.);e[:4,1]=1;e[4:6,2]=1;e[6:,3]=1;q=[1,2,3]
  self.assertEqual(score(e,q),1.);self.assertAlmostEqual(score(e,q,[3]*3),-8/3)
  a=feasible(e,q,1.);self.assertEqual(a['forced_short'],[1]);self.assertGreater(a['paths'],0)
 def test_exhaustive(self):
  rng=np.random.default_rng(1363);z=rng.normal(size=(13,39));q=[1,2,1]
  for threshold in (-1.,0.,.5):
   paths=[]
   for ds in itertools.product(range(2,19),repeat=3):
    if sum(ds)>len(z):continue
    st=len(z)-sum(ds);v=[]
    for d,p in zip(ds,q):v.append(z[st:st+d,p].mean());st+=d
    if min(v)>=threshold:paths.append(ds)
   f=feasible(z,q,threshold);self.assertEqual(f['paths'],len(paths))
   self.assertEqual(f['durations'],[sorted({d[j]for d in paths})for j in range(3)])
   for j in range(3):
    m=[2]*3;m[j]=3;self.assertEqual(score(z,q,m)>=threshold,any(d[j]>=3 for d in paths))
if __name__=='__main__':unittest.main()
