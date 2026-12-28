import unittest
from collections import Counter
from cross_renderer_allocation import matched_allocations
class TestCrossRendererAllocation(unittest.TestCase):
    def test_invariants(self):
        for n in (4,8,16,28):
            f=list(range(n));a=matched_allocations(f)
            for name,d in a.items():
                self.assertEqual(set(d),set(f))
                self.assertEqual(Counter(v for p in d.values() for v in p),{v:n//2 for v in range(4)})
                for p in d.values():
                    self.assertEqual(len(set(p)),2)
                    self.assertEqual(p[0]//2!=p[1]//2,name.startswith('crossed'))
            for name in ('nested','crossed'):
                for g in f:self.assertEqual(set(a[name+'0'][g])|set(a[name+'1'][g]),set(range(4)))
            self.assertEqual(a,matched_allocations(f))
    def test_invalid(self):
        for f in ([],[1],[1,1,2,3],list(range(5))):
            with self.assertRaises(ValueError):matched_allocations(f)
if __name__=='__main__':unittest.main()
