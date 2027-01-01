import unittest
import numpy as np
from runtime import callbacks,match
class Test(unittest.TestCase):
 def test_arbitration(self):
  s=np.array([[.9,.9],[.8,.95],[.7,.8],[0.,0.],[.8,.3]]);e=np.arange(8,13)
  self.assertEqual(callbacks(s,e,[6,7],.5),[[6,1280],[7,1440],[6,1920]])
 def test_duplicates(self):
  c=match([[0,200],[0,250],[1,300],[2,900]],[(0,100,180)])
  self.assertEqual(c['matched'],1);self.assertEqual(c['duplicate'],1);self.assertEqual(c['sibling'],1);self.assertEqual(c['false'],3)
 def test_overlap(self):
  with self.assertRaises(ValueError):match([],[(0,0,1000),(1,2000,3000)])
if __name__=='__main__':unittest.main()
