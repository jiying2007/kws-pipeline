import unittest,numpy as np
from pathlib import Path
from alignment import RecentAlignment
from fast_alignment import VisibleWindow
class Test(unittest.TestCase):
 def test_match(self):
  k=RecentAlignment(Path(__file__).resolve().parent/'libviterbi.so');rng=np.random.default_rng(93)
  for T in (4,12,80):
   x=rng.normal(size=(T,96)).astype(np.float32);p=rng.random((T,40));p=np.log(p/p.sum(1,keepdims=True)).astype(np.float32);w=VisibleWindow(x,p,None)
   for q in ([1],[2,2],[3,6,4],[3,4,3,9,3,10]):
    a=k.summarize(x,p,q);b=w.summary(k,q)
    if a is None:self.assertIsNone(b)
    else:
     np.testing.assert_allclose(a[0],b[0],atol=2e-6,rtol=2e-6);np.testing.assert_allclose(a[1],b[1],atol=2e-6,rtol=2e-6);np.testing.assert_array_equal(a[2],b[2])
if __name__=='__main__':unittest.main()
