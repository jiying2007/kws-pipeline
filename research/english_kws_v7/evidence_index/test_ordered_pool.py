import unittest,itertools,numpy as np
from ordered_pool import ordered_centers,boundaries,pool_segments
class PoolTests(unittest.TestCase):
 def test_exact_optimum(self):
  grid=np.arange(5)*.02;t=np.array([.019,.021,.04]);a=ordered_centers(t,grid);opts=list(itertools.combinations(range(5),3));best=min(np.sum((t-grid[list(z)])**2) for z in opts)
  self.assertAlmostEqual(np.sum((t-grid[a])**2),best)
 def test_nonempty(self):
  b=boundaries(np.array([0,1,4]),5);np.testing.assert_array_equal(b,[0,1,3,5]);x=np.arange(5)[:,None];np.testing.assert_allclose(pool_segments(x,b)[:,0],[0,1.5,3.5])
 def test_invalid(self):
  with self.assertRaises(ValueError):ordered_centers([0.,.01],[.0])
  with self.assertRaises(ValueError):ordered_centers([.01,.01],[0,.01])
  with self.assertRaises(ValueError):pool_segments(np.ones((3,2)),[0,0,3])
if __name__=='__main__':unittest.main()
