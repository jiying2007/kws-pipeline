import unittest
from evidence_weight import evidence_weight as w
class EvidenceWeightTests(unittest.TestCase):
    def test_positive_tiers(self):
        self.assertEqual(w(strict=True,weak=False,omitted=False,body_agreement=False),1)
        self.assertEqual(w(strict=False,weak=True,omitted=False,body_agreement=True),.35)
        self.assertEqual(w(strict=False,weak=False,omitted=False,body_agreement=True),0)
    def test_omissions_are_independent(self):
        self.assertEqual(w(strict=True,weak=True,omitted=True,body_agreement=False),0)
        self.assertEqual(w(strict=False,weak=False,omitted=True,body_agreement=True),1)
    def test_reject_truthy(self):
        with self.assertRaises(ValueError):w(strict=1,weak=False,omitted=False,body_agreement=False)
