import unittest
import json
from pathlib import Path
import numpy as np
from native import encode,style_row
from marks import map_spans
class Test(unittest.TestCase):
 def test_role(self):
  v={'s':61,'ˈ':156,'A':24,' ':16,'v':64,'b':44,'l':54,'n':56,'W':39}
  a,g,s=encode([['S','EY1'],['V','EY1','L'],['N','AW1']],v)
  b,h,t=encode([['S','EY1'],['B','EY1','L'],['N','AW1']],v)
  self.assertEqual(g,h);self.assertEqual(a.shape,b.shape);self.assertEqual(np.where(a!=b)[1].tolist(),[g[2][0]]);self.assertEqual(a[0,g[2][0]],v['v']);self.assertEqual(b[0,g[2][0]],v['b']);self.assertEqual(a[0,-2:].tolist(),[10,0])
 def test_style_duration(self):
  ids=np.zeros((1,5),np.int64);p=np.arange(510*256).reshape(510,256);np.testing.assert_array_equal(style_row(p,ids)[0],p[4])
  self.assertEqual(map_spans([1,2,1],[(1,2)],600,2,3,2400,1600),[[400,1200]])
  with self.assertRaises(ValueError):map_spans([1,2,1],[(1,2)],600,2,3,2399,1600)
if __name__=='__main__':unittest.main()
