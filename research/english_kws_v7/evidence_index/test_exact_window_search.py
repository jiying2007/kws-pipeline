import unittest
import numpy as np
from exact_window_search import exhaustive_age_scores,query_events
from monotonic_query_match import monotone_score
class TestExactWindowSearch(unittest.TestCase):
    def test_independent_fixed_slices(self):
        rng=np.random.default_rng(618)
        x=rng.normal(size=(17,4));got=exhaustive_age_scores(x,8)
        for t in range(len(x)):
            for a in range(1,9):
                if a>t+1 or a<4:self.assertTrue(np.isneginf(got[t,a-1]))
                else:self.assertAlmostEqual(got[t,a-1],monotone_score(x[t-a+1:t+1],False),places=6)
    def test_normalized_start_reversal(self):
        x=np.array([[1,1],[2,2],[2,2]],float);s=exhaustive_age_scores(x,3)
        self.assertAlmostEqual(s[2,1],2);self.assertAlmostEqual(s[2,2],5/3,places=6)
        self.assertGreater(s[2,1],s[2,2])
    def test_event_emission_not_peak(self):
        s=np.array([[-np.inf,-np.inf],[.1,-np.inf],[.3,0],[.2,0],[-.1,-.1],[.1,0],[.1,0]],float)
        l=np.tile([0.,1.],(len(s),1));d=np.arange(len(s))*640+880
        events,counts=query_events(s,l,0,d)
        self.assertEqual([x['tick'] for x in events['rise']],[1,5])
        self.assertEqual([x['tick'] for x in events['two']],[2,6])
        self.assertEqual([x['tick'] for x in events['peak-delay']],[4])
        self.assertEqual(events['peak-delay'][0]['sample'],d[4])
        self.assertEqual(counts['high_ticks'],5)
    def test_invalid(self):
        with self.assertRaises(ValueError):exhaustive_age_scores(np.ones((3,4)),3)
        with self.assertRaises(ValueError):query_events(np.array([[np.nan]]),np.ones((1,2)),0,[1])
if __name__=='__main__':unittest.main()
