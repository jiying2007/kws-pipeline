import unittest
from phrase_lattice import phrase_paths,minimum_edit,edit_events
class T(unittest.TestCase):
 def test_variants(self):
  d={'a':{('AH0',),('EY1',)},'b':{('B',)}}
  self.assertEqual(phrase_paths(['a','b'],d,{'AH','EY','B'}),[('AH','B'),('EY','B')])
  self.assertEqual(minimum_edit(['EY','B'],[('AH','B'),('EY','B')]),(0,2,('EY','B')))
  with self.assertRaises(ValueError):phrase_paths(['a','b'],d,{'AH','B'})
  with self.assertRaises(ValueError):phrase_paths(['a','b'],d,{'AH','EY','B'},cap=1)
 def test_missing(self):
  with self.assertRaises(ValueError):phrase_paths(['unknown'],{},set())
 def test_edit_events(self):
  a=edit_events(['A','B','C'],['A','X','C','Y'])
  self.assertEqual(a,[('match','A','A'),('sub','B','X'),('match','C','C'),('ins',None,'Y')])
  self.assertEqual(edit_events(['A'],[]),[('del','A',None)])
if __name__=='__main__':unittest.main()
