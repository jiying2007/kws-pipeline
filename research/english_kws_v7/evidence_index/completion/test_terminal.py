import unittest,itertools,math,sys
import numpy as np,torch
from terminal import terminal,partition_bins
class T(unittest.TestCase):
 def test_exact_enumeration(self):
  rng=np.random.default_rng(1351)
  for n in range(3,9):
   for m in range(1,n+1):
    x=rng.normal(size=(m,n));e=torch.tensor(x[None],dtype=torch.float64);v=torch.ones((1,n),dtype=torch.bool);L=torch.tensor([m]);d=terminal(e,v,L)[0].numpy()
    y=np.zeros(n)
    for path in itertools.combinations(range(n),m):y[path[-1]]+=math.exp(sum(x[j,i]for j,i in enumerate(path)))
    np.testing.assert_allclose(np.exp(d),y,rtol=1e-12,atol=1e-12)
    for k in range(1,n):
     a,b,c=partition_bins(torch.tensor(d[None]),v,k);self.assertAlmostEqual(math.exp(float(a)),float(y.sum()),places=10);self.assertAlmostEqual(math.exp(float(b)),float(y[-k:].sum()),places=10);self.assertAlmostEqual(math.exp(float(c)),float(y[:-k].sum()),places=10)
 def test_padded_batch(self):
  e=torch.randn(3,4,8,dtype=torch.float64);v=torch.tensor([[0,0,1,1,1,1,1,1],[0,1,1,1,1,1,1,1],[1]*8],dtype=torch.bool);l=torch.tensor([1,3,4])
  d=terminal(e,v,l)
  for i in range(3):
   a=terminal(e[i:i+1,:int(l[i]),v[i]],torch.ones(1,int(v[i].sum()),dtype=torch.bool),l[i:i+1]);torch.testing.assert_close(d[i,v[i]],a[0])
 def test_translation_counterexample(self):
  # On 16 slots with two sharp peaks and constant baseline, same path mass and max summaries.
  def f(a,b):
   z=torch.zeros(1,2,16,dtype=torch.float64);z[0,0,a]=10;z[0,1,b]=10;v=torch.ones(1,16,dtype=torch.bool);l=torch.tensor([2]);d=terminal(z,v,l);t,r,s=partition_bins(d,v,2)
   return float(t),float(torch.exp(r-t)),tuple(z.max(-1).values.flatten().tolist())
  a=f(2,4);b=f(12,14);self.assertAlmostEqual(a[0],b[0],places=10);self.assertEqual(a[2],b[2]);self.assertLess(a[1],.01);self.assertGreater(b[1],.99)
 def test_invalid(self):
  with self.assertRaises(ValueError):terminal(torch.zeros(1,2,3),torch.tensor([[0,0,1]],dtype=torch.bool),torch.tensor([2]))
if __name__=='__main__':unittest.main()
