import unittest
from root_pair_summary import pair_summary
class RootPairSummaryTests(unittest.TestCase):
    def test_count_counterexample(self):
        def build(pairs):
            return {r:{g:{0:r in p,1:r in p} for g,p in enumerate(pairs)}for r in ('a','b','c')}
        strata={0:'RM',1:'RM',2:'RM'}
        a=pair_summary(build([('a','b'),('a','c'),('b','c')]),strata)
        b=pair_summary(build([('a','b')]*3),strata)
        self.assertEqual(a['a|b']['RM']['complete_families'],1)
        self.assertEqual(b['a|b']['RM']['complete_families'],3)
        self.assertEqual(a['a|b|c']['RM']['complete_families'],0)
    def test_role_mismatch(self):
        self.assertEqual(pair_summary({'a':{1:{0:True,1:False}},'b':{1:{0:False,1:True}}},{1:'VB'})['a|b']['VB']['complete_families'],0)
    def test_missing_family(self):
        with self.assertRaises(ValueError):pair_summary({'a':{1:{0:True,1:True}},'b':{}},{1:'SZ'})
    def test_nonbool(self):
        with self.assertRaises(ValueError):pair_summary({'a':{1:{0:True,1:True}},'b':{1:{0:1,1:True}}},{1:'SZ'})
