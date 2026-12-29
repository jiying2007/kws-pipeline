import unittest
from recipe_selection import summarize,select_development
class RecipeSelectionTests(unittest.TestCase):
    def test_cross_root_and_natural_tie(self):
        f={r:{a:{0:(r!='c')}for a in ('natural','boundary','splice')}for r in 'abc'}
        q={r:{a:{'0-0':(r!='c'),'0-1':(r!='c')}for a in ('natural','boundary','splice')}for r in 'abc'}
        z=select_development(f,q);self.assertEqual(z['families2'],1);self.assertEqual(z['families3'],0);self.assertEqual(set(z['recipe'].values()),{'natural'})
    def test_diagnostic_not_eligible(self):
        f={r:{'natural':{0:False},'boundary':{0:False},'splice':{0:True}}for r in 'abc'};q={r:{a:{'0-0':x[0]}for a,x in v.items()}for r,v in f.items()};z=select_development(f,q);self.assertEqual(z['families3'],0)
        with self.assertRaises(ValueError):select_development(f,q,('natural','splice'))
    def test_mismatched_ids(self):
        with self.assertRaises(ValueError):summarize({'a':'natural','b':'natural'},{'a':{'natural':{0:True}},'b':{'natural':{1:True}}},{'a':{'natural':{0:True}},'b':{'natural':{1:True}}})
