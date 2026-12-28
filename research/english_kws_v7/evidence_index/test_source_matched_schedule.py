import unittest
import numpy as np
from source_matched_schedule import paired_schedule,validate_pairs,source_budget
class SourceMatchedScheduleTests(unittest.TestCase):
    def test_budget_and_determinism(self):
        s=paired_schedule(6,64,1064)
        np.testing.assert_equal(s,paired_schedule(6,64,1064))
        self.assertEqual(source_budget(s,'mixed'),(64,64))
        self.assertEqual(source_budget(s,'old'),(128,0))
        self.assertTrue(np.all(s<6))
    def test_partition_and_identity(self):
        a=dict(path=[1,2],partition='dev',i=1);b=dict(path=[1,2],partition='dev',i=2)
        self.assertEqual(validate_pairs([(a,b)],set()),1)
        for c,forbidden in [(dict(b,path=[2]),set()),(dict(b,partition='held'),set()),(b,{2})]:
            with self.assertRaises(ValueError):validate_pairs([(a,c)],forbidden)
    def test_duplicate(self):
        a=dict(path=[1],partition='dev',i=1);b=dict(path=[1],partition='dev',i=2)
        with self.assertRaises(ValueError):validate_pairs([(a,b),(a,b)],set())
if __name__=='__main__':unittest.main()
