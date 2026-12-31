import unittest
from teacher_join import paired_stats,compare,support
def row(role,**kw):
    return dict(key=str(role),pair=0,role=role,unique=True,foil=0,foreign=0,exact=True,relative=True,ref=.2,conditional=.99)|kw
class Tests(unittest.TestCase):
    def test_support(self):
        self.assertTrue(support(row(0)))
        self.assertFalse(support(row(0,ref=.001)))
        self.assertFalse(support(row(0,foil=1)))
    def test_pairs(self):
        v=paired_stats([row(0),row(1,ref=.001)])
        self.assertEqual(v['complete'],1);self.assertEqual(v['support_pairs'],0)
        with self.assertRaises(ValueError):paired_stats([row(0),row(0)])
    def test_join(self):
        v=compare([row(0),row(1,foil=1,unique=False)],[row(0,ref=.001),row(1)])
        self.assertEqual(v['a_only_support'],1);self.assertEqual(v['b_only_support'],1);self.assertEqual(v['a_new_foil'],1)
        with self.assertRaises(ValueError):compare([row(0)],[row(1)])
if __name__=='__main__':unittest.main()
