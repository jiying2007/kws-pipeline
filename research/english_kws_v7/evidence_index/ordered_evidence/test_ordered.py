import unittest,itertools,numpy as np
from ordered import ordered,substring_mass
class Tests(unittest.TestCase):
 def test_reuse(self):
  x=np.array([[-4,3,-4],[-4,3,-4]])
  self.assertEqual(x.max(1).sum(),6)
  s,w,p=ordered(x);self.assertEqual(s,-.5);self.assertEqual(w,-4);self.assertEqual(len(set(p)),2)
 def test_mean(self):
  self.assertEqual(np.mean([2]*5+[-1]),1.5)
 def test_order(self):
  x=np.array([[4,-4],[-4,4]])
  self.assertEqual(ordered(x)[0],4);self.assertEqual(ordered(x[::-1])[0],-4)
 def test_random(self):
  rng=np.random.default_rng(1338)
  for n in range(2,9):
   for m in range(1,n+1):
    x=rng.integers(-5,6,(m,n));a=ordered(x);b=max(sum(x[i,j]for i,j in enumerate(ix))/m for ix in itertools.combinations(range(n),m))
    self.assertAlmostEqual(a[0],b)
 def test_ctc_mass(self):
  rng=np.random.default_rng(1338)
  for n in range(1,5):
   p=rng.random((n,4));p/=p.sum(1,keepdims=True)
   for query in [(1,),(1,1),(1,2),(2,1),(1,2,1)]:
    brute=0
    for raw in itertools.product(range(4),repeat=n):
     out=[];last=0
     for c in raw:
      if c!=last and c not in (0,3):out.append(c)
      last=c
     if any(tuple(out[i:i+len(query)])==query for i in range(len(out)-len(query)+1)):brute+=np.prod(p[np.arange(n),raw])
    a,b=substring_mass(p,query,0,(3,));self.assertAlmostEqual(a,brute,places=12);self.assertAlmostEqual(a+b,1,places=12)
if __name__=='__main__':unittest.main()
