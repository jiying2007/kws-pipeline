import unittest
from focal_repair_ceiling import classify_focal_repair as c
class Repair(unittest.TestCase):
    def test_exact(self):self.assertEqual(c(['A','V','B'],['A','V','B'],1,'B'),'exact')
    def test_flip(self):self.assertEqual(c(['A','V','N'],['A','B','N'],1,'B'),'focal_flip_only')
    def test_omit(self):self.assertEqual(c(['A','V','N'],['A','N'],1,'B'),'focal_omit_only')
    def test_other(self):
        self.assertEqual(c(['A','V','N'],['V','N'],1,'B'),'residual')
        self.assertEqual(c(['A','V','N'],['A','B','M'],1,'B'),'residual')
    def test_invalid(self):
        for i in (-1,3,True):
            with self.assertRaises(ValueError):c(['A','V','N'],[],i,'B')
        with self.assertRaises(ValueError):c(['V'],['V'],0,'V')
if __name__=='__main__':unittest.main()
