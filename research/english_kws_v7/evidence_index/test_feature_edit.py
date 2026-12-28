import unittest
from feature_edit import feature_edit
class FeatureEditTests(unittest.TestCase):
    def test_identity_sub_and_gap(self):
        a=(1,0,-1,1);b=(1,1,1,1)
        self.assertEqual(feature_edit([a],[a]),0)
        self.assertEqual(feature_edit([a],[b]),.5)
        self.assertEqual(feature_edit([a],[b],"half_unspecified"),.375)
        self.assertEqual(feature_edit([a,a],[a]),1)
        self.assertEqual(feature_edit([a],[a,a]),1)
    def test_unknown_never_drops(self):
        a=(1,0,-1,1)
        self.assertEqual(feature_edit([a],[None]),1)
        self.assertEqual(feature_edit([a],[a,None]),1)
        self.assertEqual(feature_edit([None],[None]),1)
    def test_invalid(self):
        for x,y in [([(1,)],[(1,0)]),([(2,)],[(1,)]),([()],[])]:
            with self.assertRaises(ValueError):feature_edit(x,y)
