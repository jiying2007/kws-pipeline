import unittest,numpy as np
from reduction import reduce,win
class Test(unittest.TestCase):
 def test_off(self):
    v=np.array([[5,4,2],[2,3,6],[0,1,0]]);r=reduce(v,np.array([1,0,0],bool))
    self.assertTrue(win(r['near_target'],r['all_same']));self.assertFalse(win(r['near_target'],r['all_off']));self.assertEqual(r['global_comp'],(6.,1,2))
 def test_near_not_same(self):
    r=reduce(np.array([[5,3],[4,6],[0,0]]),np.array([1,1,0],bool));self.assertTrue(win(r['near_target'],r['all_same']));self.assertFalse(win(r['near_target'],r['all_near']))
 def test_tie(self):
    r=reduce(np.array([[5,5],[5,2]]),np.array([1,0],bool));self.assertFalse(win(r['near_target'],r['all_same']));self.assertFalse(win(r['near_target'],r['off_target']));self.assertIsNone(r['absent_near'])
 def test_no_near(self):
    self.assertIsNone(reduce(np.ones((2,2)),np.zeros(2,bool))['near_target'])
if __name__=='__main__':unittest.main()
