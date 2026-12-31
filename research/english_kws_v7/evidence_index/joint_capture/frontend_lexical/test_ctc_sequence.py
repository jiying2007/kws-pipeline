import itertools,unittest
import numpy as np
from ctc_sequence import log_probability
class CTC(unittest.TestCase):
 def test_exact_bruteforce(self):
  q=np.array([[.2,.5,.3],[.6,.2,.2],[.3,.5,.2],[.6,.1,.3]])
  for target in ([],[1],[1,1],[1,2],[2,1,2]):
   total=0.
   for path in itertools.product(range(3),repeat=len(q)):
    collapsed=[c for i,c in enumerate(path)if c and (i==0 or c!=path[i-1])]
    if collapsed==target:total+=np.prod([q[i,c]for i,c in enumerate(path)])
   self.assertAlmostEqual(np.exp(log_probability(np.log(q),target)),total,places=12)
 def test_repeat_impossible(self):
  self.assertEqual(log_probability(np.log(np.full((2,3),1/3)),[1,1]),-np.inf)
 def test_unknown(self):
  with self.assertRaises(ValueError):log_probability(np.log(np.full((2,3),1/3)),[0])
if __name__=='__main__':unittest.main()
