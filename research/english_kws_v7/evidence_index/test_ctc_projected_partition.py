import unittest,itertools
import numpy as np
from ctc_projected_partition import projected_exact_mass,projected_partition,project_counts,projected_occurrence
class ProjectedPartitionTests(unittest.TestCase):
 def test_exhaustive_projection(self):
  p=np.array([[.1,.4,.3,.2],[.3,.1,.3,.3],[.2,.4,.2,.2]])
  mapping=[(),(1,),(),(1,2)];want={}
  for a in itertools.product(range(4),repeat=3):
   q=tuple(v for k,x in enumerate(a)if x and(k==0 or x!=a[k-1])for v in mapping[x]);want[q]=want.get(q,0)+np.prod(p[np.arange(3),a])
  for q,m in want.items():
   self.assertAlmostEqual(projected_exact_mass(np.log(p),q,mapping),m,places=14)
   if q:self.assertAlmostEqual(projected_occurrence(np.log(p),q,mapping),sum(v for a,v in want.items()if any(a[j:j+len(q)]==q for j in range(len(a)-len(q)+1))),places=14)
  np.testing.assert_allclose(projected_partition(np.log(p),[(),(1,),(1,1)],mapping),[want[()],want[(1,)],want[(1,1)],1-want[()]-want[(1,)]-want[(1,1)]])
  # raw ignored label breaks otherwise contiguous raw repeat
  logits=np.log(np.array([[.0001,.9997,.0001,.0001],[.0001,.0001,.9997,.0001],[.0001,.9997,.0001,.0001]]));self.assertGreater(projected_exact_mass(logits,(1,1),mapping),.99)
 def test_counts(self):np.testing.assert_equal(project_counts([0,2,3,4],[(),(1,),(),(1,2)],3),[0,6,4])
if __name__=='__main__':unittest.main()
