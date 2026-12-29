import unittest
import numpy as np
from query_path_audit import collapse_spans,min_substring_edit,assess,prefix_body_decomposition
def p(ids,n=5):
    x=np.full((len(ids),n),-10.);x[np.arange(len(ids)),ids]=0.;return x
class QueryPathAuditTests(unittest.TestCase):
    def test_repeat_blank_and_age(self):
        x=p([0,1,1,0,1,2,2,0,0,0])
        self.assertEqual(collapse_spans(x),[[1,1,2],[1,4,4],[2,5,6]])
        a=assess(x,[1,1,2],5);self.assertTrue(a['exact']);self.assertTrue(a['recent_exact']);self.assertEqual(a['last_token_start_frame'],5);self.assertEqual(a['last_token_end_frame'],6)
        self.assertFalse(assess(x,[1,1,2],4)['recent_exact'])
    def test_min_edit(self):
        self.assertEqual(min_substring_edit([1,2,3],[4,1,2,3,4]),0)
        self.assertEqual(min_substring_edit([1,2,3],[4,1,3,4]),1)
        self.assertEqual(min_substring_edit([1,2],[]),2)
    def test_invalid(self):
        with self.assertRaises(ValueError):assess(p([0,1]),[0])
        with self.assertRaises(ValueError):collapse_spans(np.array([[np.nan,0.]]))
    def test_prefix_body_boundary(self):
        x=p([1,0,2,0,4,0,3,0])
        a=prefix_body_decomposition(x,[1,2],[3],[4]);self.assertTrue(a['prefix_exact']);self.assertTrue(a['body_exact']);self.assertFalse(a['full_adjacent']);self.assertTrue(a['boundary_only']);self.assertEqual(a['min_gap'],1)
        self.assertFalse(prefix_body_decomposition(x,[1,2],[3],[])['boundary_only'])
        with self.assertRaises(ValueError):prefix_body_decomposition(x,[1,2],[3],[2])
    def test_bounded_prefix_only(self):
        from query_path_audit import bounded_prefix_variants
        self.assertEqual(bounded_prefix_variants([[1,2],[1,3],[1,2]],[4,5]),[(1,2,4,5),(1,3,4,5)])
        with self.assertRaises(ValueError):bounded_prefix_variants([[1],[2]],[3],1)
        with self.assertRaises(ValueError):bounded_prefix_variants([[0]],[3])
