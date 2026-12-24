import unittest,numpy as np
from phase_grid import interleave_phase_grid,nearest_grid_indices
class PhaseGridTests(unittest.TestCase):
    def test_geometry(self):
        # Native center relative 0,4,8; extra left shifts earlier by 1,2,3.
        p=[np.arange(0,9,4)[:,None],np.arange(-1,12,4)[:,None],np.arange(-2,11,4)[:,None],np.arange(-3,10,4)[:,None]]
        a,b,g=interleave_phase_grid(p,4,[0,1,2,3]);np.testing.assert_array_equal(g,np.arange(9));np.testing.assert_array_equal(a[:,0],g)
        np.testing.assert_array_equal(b[:,0],[0,0,0,4,4,4,4,8,8]);np.testing.assert_array_equal(a[::4],p[0])
    def test_invalid(self):
        a=np.zeros((3,2))
        for phases,offsets in [([a,a],[0,1]),([a,a[:1]],[0,2]),([a,a*float('nan')],[0,2])]:
            with self.assertRaises(ValueError):interleave_phase_grid(phases,4,offsets)
    def test_nearest(self):
        np.testing.assert_array_equal(nearest_grid_indices([2,4.1],[0,4,8]),[0,1])
if __name__=='__main__':unittest.main()
