import unittest
from exact_length_batches import exact_length_batches,hidden_parity_pass
class ExactLengthTest(unittest.TestCase):
    def test_group(self):
        self.assertEqual(exact_length_batches([4,1,4,1,4],2),[[1,3],[0,2],[4]])
    def test_coverage(self):
        n=[1,2,3,2,1,3,3];b=exact_length_batches(n,2)
        self.assertEqual(sorted(i for a in b for i in a),list(range(len(n))))
        self.assertTrue(all(len({n[i] for i in a})==1 and len(a)<=2 for a in b))
    def test_invalid(self):
        for n in ([0],[-1],[True],[1.5]):
            with self.assertRaises(ValueError):exact_length_batches(n,2)
        with self.assertRaises(ValueError):exact_length_batches([1],0)
    def test_hidden(self):
        self.assertTrue(hidden_parity_pass([dict(greedy_equal=True,errors={'4':1e-5,'logp':1e-5})],['4','logp']))
        for errors in ({'4':1e-3,'logp':0.},{'logp':0.},{'4':None,'logp':0.},{'4':float('nan'),'logp':0.}):
            self.assertFalse(hidden_parity_pass([dict(greedy_equal=True,errors=errors)],['4','logp']))
        self.assertFalse(hidden_parity_pass([],['4','logp']))
if __name__=='__main__':unittest.main()
