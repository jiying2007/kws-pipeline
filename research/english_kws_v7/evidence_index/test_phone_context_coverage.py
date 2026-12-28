import unittest
from phone_context_coverage import coverage_delta,phone_contexts
class Context(unittest.TestCase):
    def test_delta(self):
        z=coverage_delta([['A','B']],[['A','C'],['C','B']],[['A','C','B']])
        self.assertEqual(z['bigrams'],dict(base=1,expanded=3,new=2,held_total=2,held_base_intersection=0,held_expanded_intersection=2))
    def test_duplicate(self):self.assertEqual(phone_contexts([['A','B'],['A','B']])['bigrams'],{('A','B')})
    def test_empty(self):
        with self.assertRaises(ValueError):phone_contexts([[]])
if __name__=='__main__':unittest.main()
