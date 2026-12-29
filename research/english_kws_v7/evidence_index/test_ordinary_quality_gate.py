import unittest
from ordinary_quality_gate import Evidence,qualify,complete_family
class OrdinaryQualityGateTests(unittest.TestCase):
    def test_positive(self):
        self.assertTrue(qualify(Evidence(True,True,True,True,True,False,False,False,False)))
    def test_omission_and_unknown(self):
        self.assertFalse(qualify(Evidence(True,True,True,True,True,False,False,True,False)))
        self.assertFalse(qualify(Evidence(True,True,False,True,True,False,False,False,False)))
        with self.assertRaises(ValueError):qualify(Evidence(True,True,None,True,True,False,False,False,False))
    def test_family(self):
        self.assertFalse(complete_family({0:True,1:False}));self.assertTrue(complete_family({0:True,1:True}))
        with self.assertRaises(ValueError):complete_family({0:True})
