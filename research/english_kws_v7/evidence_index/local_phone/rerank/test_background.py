import unittest,itertools,numpy as np,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1356_ownership'))
from ownership import forward_backward,stream_grid
from background import free_windows,score_bank,rerank_bank,sparse_score_bank
class Tests(unittest.TestCase):
 def test_enumerate(self):
  rng=np.random.default_rng(23);p=rng.dirichlet(np.ones(4),size=6);x=np.log(p)
  for n in range(3,7):
   for u in range(1,4):
    z=free_windows(x,np.array([n]),n,u)[0];v=[forward_backward(x[:n],list(q))[0]for q in itertools.product(range(4),repeat=u)]
    self.assertAlmostEqual(z,np.logaddexp.reduce(np.array(v)*n)/n,places=12)
    self.assertAlmostEqual(sum(np.exp((np.array(v)-z)*n)),1.,places=12)
 def test_single_dominant(self):
  p=np.tile([.01,.95,.01,.03],(30,1));x=np.log(p);z=free_windows(x,np.array([30]),30,3)[0];a=forward_backward(x,[0,1,2])[0];self.assertLess(a-z,-.4)
 def test_bank(self):
  rng=np.random.default_rng(5);x=np.log(rng.dirichlet(np.ones(6),size=70));ends=np.arange(8,61,4);Q=[[0,1,2],[3,4,5],[1,1,2,3]];G=[stream_grid(x,q,ends)for q in Q];r=np.stack([v.max(1)for v in G],1);j=np.stack([v.argmax(1)for v in G],1);y,a,b,n=score_bank(x,ends,Q,r,j)
  for i,e in enumerate(ends):
   for k,q in enumerate(Q):
    if r[i,k]<-1e5:continue
    t=(4,6,8,10)[j[i,k]]*len(q);s=free_windows(x,np.array([e]),t,len(q))[0];self.assertAlmostEqual(y[i,k],s,places=12);self.assertLessEqual(a[i,k],r[i,k]+1e-12);self.assertLessEqual(b[i,k],a[i,k]+1e-12)
 def test_causal(self):
  rng=np.random.default_rng(8);x=np.log(rng.dirichlet(np.ones(5),size=80));v=free_windows(x,np.array([40]),30,3);x[40:]=0;np.testing.assert_array_equal(v,free_windows(x,np.array([40]),30,3))
 def test_bg_rerank_exact(self):
  rng=np.random.default_rng(18);x=np.log(rng.dirichlet(np.ones(6),size=72));ends=np.arange(12,69,4);q=[[0,1,2],[3,4,5],[1,2,2,3]]
  a=rerank_bank(x,ends,q);b=rerank_bank(x,ends,q,False)
  for i in range(3):np.testing.assert_array_equal(a[i],b[i])
  self.assertLessEqual(a[3],b[3])
 def test_sparse_active_parity(self):
  rng=np.random.default_rng(7);x=np.log(rng.dirichlet(np.ones(6),size=60));e=np.arange(8,61,4);Q=[[0,1,2],[3,4,5]];g=[stream_grid(x,q,e)for q in Q];r=np.stack([v.max(1)for v in g],1);j=np.stack([v.argmax(1)for v in g],1);a=score_bank(x,e,Q,r,j)
  for th in (.025,.15,.2,.4):
   b=sparse_score_bank(x,e,Q,r,j,np.log(th));active=a[2].max(1)>=np.log(th);np.testing.assert_array_equal(active,b[2].max(1)>=np.log(th));np.testing.assert_array_equal(a[2][active].argmax(1),b[2][active].argmax(1));self.assertLessEqual(b[3],a[3])
if __name__=='__main__':unittest.main()
