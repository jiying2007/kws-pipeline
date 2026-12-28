import itertools,unittest,numpy as np
from contrast_ctc_diagnostic import ctc
class ExactCtcTests(unittest.TestCase):
 def test_exhaustive_repeated_label(self):
  probs=np.array([[.2,.5,.3],[.3,.4,.3],[.2,.6,.2],[.2,.3,.5]])
  for path in ([1],[1,1],[1,2],[2,1]):
   def collapse(p):
    return [x for j,x in enumerate(p)if x and (not j or x!=p[j-1])]
   z=[np.prod([probs[i,x]for i,x in enumerate(p)])for p in itertools.product(range(3),repeat=4)if collapse(p)==path]
   total,best,spans=ctc(path,np.log(probs))
   self.assertAlmostEqual(np.exp(total),sum(z),places=14)
   self.assertAlmostEqual(np.exp(best),max(z),places=14)
   self.assertEqual(len(spans),len(path))
   if len(path)==2 and path[0]==path[1]:self.assertGreater(spans[1][0],spans[0][1])
