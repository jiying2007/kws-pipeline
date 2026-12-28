import unittest
from piper_ids import ids_for
class TestNativePiperIds(unittest.TestCase):
    def test_exact_sequence(self):
        inv={'^':[1],'$':[2],'_':[0],' ':[3],'ˈ':[4],'k':[5],'æ':[6],'.':[7]}
        chars,ids=ids_for(['<bos>','k','æ','<sp>','k','<eos>'],[0,0,1,0,0,0],inv)
        self.assertEqual(chars,['k','ˈ','æ',' ','k','.']);self.assertEqual(ids,[1,5,0,4,0,6,0,3,0,5,0,7,0,2])
    def test_fail_missing(self):
        with self.assertRaises(ValueError):ids_for(['<bos>','ɹ','<eos>'],[0,0,0],{'^':[1],'_':[0],'$':[2]})
if __name__=='__main__':unittest.main()
