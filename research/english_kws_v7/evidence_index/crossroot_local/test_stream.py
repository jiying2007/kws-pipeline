import unittest
from stream import match_events
class Tests(unittest.TestCase):
 def test_one_to_one(self):
  r=match_events([(0,1200),(0,1300),(1,1500),(2,13000),(3,14000)],[(0,200,1000),(2,10000,12000)])
  self.assertEqual(r['matched'],2);self.assertEqual(r['duplicate'],1);self.assertEqual(r['sibling'],2)
 def test_overlap(self):
  with self.assertRaises(ValueError):match_events([],[(0,0,1000),(1,2000,8000)])
if __name__=='__main__':unittest.main()
