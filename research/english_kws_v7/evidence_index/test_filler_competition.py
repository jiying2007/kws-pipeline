import unittest
import numpy as np
from filler_competition import filler_summary, competition, calibration_features
class FillerCompetitionTests(unittest.TestCase):
    def test_half_probability(self):
        z=np.array([[[.1,0.]]]);f=np.array([[[-np.inf]]])
        # Higher than blank and other individually is weaker than >50% posterior.
        self.assertGreater(competition(z,f,'rank_blank')[0,0,0],0)
        self.assertLess(competition(z,f,'posterior')[0,0,0],0)
    def test_filler_normalized_mass(self):
        x=np.array([[[0.,-np.inf]]]);m,a=filler_summary(x)
        self.assertEqual(m[0,0],0)
        self.assertAlmostEqual(a[0,0],-np.log(2))
    def test_no_inflation_and_missing(self):
        z=np.array([[[2.,-np.inf],[1.,0.]]]);f=np.array([[[3.,-np.inf],[-np.inf,-np.inf]]])
        for mode in ('max','mean_joint','posterior'):
            s=competition(z,f,mode)
            self.assertTrue(np.all(s<=z))
            self.assertFalse(np.isnan(s).any())
            np.testing.assert_equal(np.isfinite(s),np.isfinite(z))
        self.assertTrue(np.isfinite(calibration_features(z,f,'role_filler')).all())
    def test_invalid(self):
        with self.assertRaises(ValueError):filler_summary(np.array([[[np.nan]]]))
if __name__=='__main__':unittest.main()
