import unittest
from length_stratified_metrics import length_metrics,paired_voice_metrics
class LengthTest(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual(length_metrics([dict(sha='a',refs=3,errors=0,strict=True),dict(sha='b',refs=3,errors=2,strict=False)]),{'3':dict(rows=2,refs=6,errors=2,strict=1)})
    def test_duplicate(self):
        r=dict(sha='a',refs=3,errors=0,strict=True)
        with self.assertRaises(ValueError):length_metrics([r,r])
    def test_consistency(self):
        with self.assertRaises(ValueError):length_metrics([dict(sha='a',refs=3,errors=1,strict=True)])
    def test_pairs(self):
        r=[dict(word='a',voice='F',strict=True),dict(word='a',voice='M',strict=False),dict(word='b',voice='F',strict=True),dict(word='b',voice='M',strict=True)]
        self.assertEqual(paired_voice_metrics(r),dict(words=2,both_exact=1,either_exact=2))
        with self.assertRaises(ValueError):paired_voice_metrics(r[:-1])
if __name__=='__main__':unittest.main()
