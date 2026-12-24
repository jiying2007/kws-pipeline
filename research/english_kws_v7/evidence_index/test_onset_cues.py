import unittest,numpy as np
from onset_cues import active_reference,onset_windows,interval_flux_band,interval_nasal_ratio
from consonant_cues import consonant_cues
class OnsetTests(unittest.TestCase):
    def test_reference_invariance(self):
        x=np.random.default_rng(9).normal(size=1600);ref,count=active_reference(x);z=np.r_[np.zeros(400),x,np.zeros(1200)]
        zr,zn=active_reference(z);self.assertEqual(count,zn);self.assertAlmostEqual(ref,zr)
        a=onset_windows(x,.05,ref);b=onset_windows(z,.075,zr)
        for v,w in zip(a,b):self.assertAlmostEqual(v['high_rel_db'],w['high_rel_db'],places=10)
        self.assertAlmostEqual(active_reference(3*x)[0],9*ref)
    def test_legacy_and_edge(self):
        x=np.random.default_rng(7).normal(size=1600);p=np.mean(x*x)
        a=onset_windows(x,.05,p);b=consonant_cues(x,16000,.05)
        for v,w in zip(a,b):self.assertAlmostEqual(v['high_rel_db'],w['high_rel_db'],places=10)
        self.assertEqual([q['valid'] for q in onset_windows(x,.0125,p)],[False,True,True])
        self.assertEqual([q['valid'] for q in onset_windows(x,.0225,p)],[True,True,True])
    def test_interval(self):
        x=np.random.default_rng(7).normal(size=1600);p=np.mean(x*x)
        self.assertEqual(len(interval_flux_band(x,.02,.04,p)['high_rel_db']),3)
        self.assertEqual(interval_flux_band(x,.02,.023,p)['high_rel_db'],[])
        with self.assertRaises(ValueError):interval_flux_band(x,.03,.02,p)
        with self.assertRaises(ValueError):active_reference(np.zeros(80))
    def test_ratio_reference_scale(self):
        x=np.random.default_rng(5).normal(size=1600);p=np.mean(x*x)
        a=interval_nasal_ratio(x,.02,.04,p);b=interval_nasal_ratio(2*x,.02,.04,4*p)
        self.assertEqual(len(a['ratio_db']),3);np.testing.assert_allclose(a['ratio_db'],b['ratio_db'])
if __name__=='__main__':unittest.main()
