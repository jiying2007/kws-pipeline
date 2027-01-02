import sys,unittest,math,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
sys.path[:0]=[str(R/'v1356_ownership'),str(R/'v1357_rerank'),str(P)]
from adaptive import batch_grid,mine,fast_grid
from ownership import stream_grid
from background import free_windows
class Tests(unittest.TestCase):
 def test_grid(self):
  rng=np.random.default_rng(1360);z=rng.normal(-3,1,(92,40));e=np.arange(8,93,4)
  for u in (3,4,6,8):
   q=rng.integers(0,39,(9,u));g=batch_grid(z,q,e)
   np.testing.assert_allclose(g,np.stack([stream_grid(z,list(w),e)for w in q]),atol=1e-12)
   np.testing.assert_allclose(g,fast_grid(z,q,e),atol=1e-12)
 def test_exact(self):
  rng=np.random.default_rng(42);z=rng.normal(-2,1,(88,40));e=np.arange(8,89,4)
  qs=[tuple(rng.integers(0,39,u))for u in (3,3,4,5,6,8)] 
  cut=-12.;gt=[]
  for q in qs:
   g=stream_grid(z,list(q),e);raw=g.max(1);bins=g.argmax(1);a=[]
   for j,r in enumerate(raw):
    if r<cut:continue
    n=(4,6,8,10)[bins[j]]*len(q);f=free_windows(z,np.array([e[j]]),n,len(q))[0];a.append((r+min(0.,r-f)*n/len(q),int(e[j]),n))
   if a:
    v=max(a,key=lambda x:(x[0],-x[1]))
    if v[0]>=cut:gt.append((q,v))
  gt=sorted(gt,key=lambda k:(-k[1][0],k[0],k[1][1]))[:3]
  h,_=mine(z,e,qs,3,{},cut)
  self.assertEqual([a[0]for a in gt],[a[0]for a in h])
  np.testing.assert_allclose([a[1]for a in gt],[a[1]for a in h],atol=1e-12)
if __name__=='__main__':unittest.main()
