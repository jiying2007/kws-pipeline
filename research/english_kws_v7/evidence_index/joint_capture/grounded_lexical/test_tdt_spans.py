import unittest
from tdt_spans import word_spans
class Test(unittest.TestCase):
 def test_split(self):
  a=word_spans([' P','le','ase',' say',' very','.'],[0,.08,.16,.24,.32,.40],[.08]*6)
  self.assertEqual([r['word']for r in a],['please','say','very']);self.assertEqual(a[-1]['start'],5120);self.assertEqual(a[-1]['end'],6400)
 def test_bad(self):
  with self.assertRaises(ValueError):word_spans(['a'],[0],[])
 def test_punctuation(self):
  a=word_spans([' word,',' a','gain'],[0,.1,.2],[.1,.1,.1])
  self.assertEqual([r['word']for r in a],['word','again'])
if __name__=='__main__':unittest.main()
