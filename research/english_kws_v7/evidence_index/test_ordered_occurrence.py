import itertools,unittest,numpy as np
from ordered_occurrence import ordered_table,curve_table
from ctc_occurrence import occurrence_probability
class OrderedOccurrenceTests(unittest.TestCase):
 def test_exact(self):
  p=np.random.default_rng(1150).random((5,4));p/=p.sum(1,keepdims=True);a=(1,2);b=(2,3);mass=0.
  for path in itertools.product(range(4),repeat=5):
   q=tuple(k for i,k in enumerate(path)if k and (i==0 or path[i-1]!=k));ok=any(q[i:i+len(a)]==a and any(q[j:j+len(b)]==b for j in range(i+len(a),len(q)))for i in range(len(q)))
   if ok:mass+=np.prod([p[i,k]for i,k in enumerate(path)])
  self.assertAlmostEqual(curve_table(np.log(p),ordered_table([a],[b],4))[-1],mass,places=12)
 def test_literal_subset(self):
  x=np.random.default_rng(3).normal(size=(9,4));v=curve_table(x,ordered_table([(1,)],[(2,)],4))[-1];self.assertGreaterEqual(v+1e-12,occurrence_probability(x,[(1,2)]))
 def test_not_overlap(self):
  x=np.full((2,3),-100.);x[0,1]=0;x[1,2]=0
  self.assertLess(curve_table(x,ordered_table([(1,2)],[(2,)],3))[-1],1e-20)
if __name__=='__main__':unittest.main()
