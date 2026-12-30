import unittest
from timit_contract import phones, variants
class ContractTest(unittest.TestCase):
    def test_convention(self):
        self.assertEqual(phones(['AH0','AH1','ZH','B']),('ax','ah','z','b'))
    def test_stop(self):
        vocab={'b':0,'bcl':1,'ax':2,'h#':3,'[PAD]':53}
        paths,n=variants(['B','AH0'],vocab)
        self.assertEqual(n,2)
        self.assertEqual(len(paths),8)
        self.assertIn((1,0,2),paths)
        self.assertIn((3,0,2,3),paths)
        self.assertTrue(all(53 not in path for path in paths))
    def test_missing(self):
        with self.assertRaises(ValueError): variants(['R'],{})
if __name__=='__main__': unittest.main()
