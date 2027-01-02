import itertools,unittest,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1355_segmental'))
from segment import numpy_score,stream_scores
from ownership import forward_backward,diagnostics,stream_grid,raw_competing,fixed_competing
class Tests(unittest.TestCase):
 def test_counterexample(self):
  for n,v in ((12,.319),(18,.436),(24,.517),(30,.574)):
   x=np.log(np.tile([.01,.95,.01,.03],(n,1)));a=diagnostics(x,[0,1,2]);b=diagnostics(x,[2,1,0])
   self.assertAlmostEqual(np.exp(a['score']),v,places=3);self.assertAlmostEqual(a['score'],b['score'],places=12)
   self.assertGreater(a['max_fraction'],.8);self.assertLess(a['deletion_margin'],0)
 def test_ordered(self):
  p=np.tile([.01,.01,.01,.03],(30,1))
  for i in range(3):p[10*i:10*i+10,i]=.95
  x=np.log(p);a=diagnostics(x,[0,1,2]);b=diagnostics(x,[2,1,0]);self.assertGreater(np.exp(a['score']),.7);self.assertLess(np.exp(b['score']),.1);self.assertGreater(a['deletion_margin'],0)
 def test_exact_occupancy(self):
  rng=np.random.default_rng(5)
  for n in range(3,8):
   for u in range(2,min(n,4)+1):
    x=np.log(rng.uniform(.01,.9,(n,4)));q=list(range(u));weights=[];states=[]
    for cut in itertools.combinations(range(1,n),u-1):
     z=(0,)+cut+(n,);s=np.concatenate([np.full(z[i+1]-z[i],i)for i in range(u)]);states.append(np.eye(u)[s]);weights.append(np.exp(x[np.arange(n),s].sum()))
    expected=np.average(states,axis=0,weights=weights);v,p=forward_backward(x,q);np.testing.assert_allclose(p,expected,atol=1e-11);self.assertAlmostEqual(v,numpy_score(x,q),places=12)
 def test_grid_parity(self):
  r=np.random.default_rng(6);x=np.log(r.uniform(.01,.95,(80,6)));e=np.arange(8,81,4)
  for q in ([0,1,2],[3,2,2,4]):
   np.testing.assert_array_equal(stream_grid(x,q,e).max(1),stream_scores(x,q,e))
 def test_competing_fixed_window(self):
  rng=np.random.default_rng(16);x=np.log(rng.uniform(.01,.95,(80,6)));q=[0,1,2];e=np.arange(12,57,4);a,b=raw_competing(x,q,e);g=stream_grid(x,q,e)
  np.testing.assert_array_equal(a,g.max(1))
  for i,t in enumerate(e):
   n=(4,6,8,10)[g[i].argmax()]*3;self.assertAlmostEqual(b[i],fixed_competing(x[t-n:t],q),places=11)
  x[56:]=0;aa,bb=raw_competing(x,q,e);np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(b,bb)
if __name__=='__main__':unittest.main()
