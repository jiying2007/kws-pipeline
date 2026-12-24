import unittest
from paired_renderer_metrics import paired_renderer_metrics
class TestPairs(unittest.TestCase):
    def test_pair(self):
        a=dict(word='a',voice='F',source='pink',sha='a',refs=3,errors=0,strict=True)
        b=dict(a,source='vtl',sha='b',errors=2,strict=False)
        self.assertEqual(paired_renderer_metrics([a,b]),dict(pairs=1,both_exact=0,either_exact=1,a_lower_error=1,b_lower_error=0,tied_error=0))
    def test_bad(self):
        a=dict(word='a',voice='F',source='pink',sha='a',refs=3,errors=0,strict=True)
        with self.assertRaises(ValueError):paired_renderer_metrics([a])
        with self.assertRaises(ValueError):paired_renderer_metrics([a,dict(a,source='vtl',sha='b',refs=4)])
        with self.assertRaises(ValueError):paired_renderer_metrics([a,dict(a,source='vtl')])
if __name__=='__main__':unittest.main()
