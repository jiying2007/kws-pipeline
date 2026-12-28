import unittest
from source_supervision import qualify_ordinary_pair

class SourceSupervisionTest(unittest.TestCase):
    def test_relative_is_not_full_sequence(self):
        x=qualify_ordinary_pair(ordinary=True,left_relative=True,right_relative=True,left_strict=(True,True),right_strict=(True,False))
        self.assertTrue(x.weak_pair)
        self.assertEqual(x.exact_rows,(True,False))
    def test_exact_individual_confidence_separate(self):
        x=qualify_ordinary_pair(ordinary=True,left_relative=False,right_relative=True,left_strict=(True,False),right_strict=(True,True))
        self.assertFalse(x.weak_pair)
        self.assertEqual(x.exact_rows,(True,False))
    def test_target_never_admitted(self):
        x=qualify_ordinary_pair(ordinary=False,left_relative=True,right_relative=True,left_strict=(True,True),right_strict=(True,True))
        self.assertFalse(x.weak_pair)
        self.assertEqual(x.exact_rows,(False,False))
    def test_malformed_evidence_fails(self):
        with self.assertRaises(ValueError):
            qualify_ordinary_pair(ordinary=True,left_relative=True,right_relative=True,left_strict=(True,),right_strict=(True,True))
        with self.assertRaises(ValueError):
            qualify_ordinary_pair(ordinary=True,left_relative=1,right_relative=True,left_strict=(True,True),right_strict=(True,True))
if __name__=='__main__':unittest.main()
