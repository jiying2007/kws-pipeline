import unittest
from onnx_tap_utils import *
class Tests(unittest.TestCase):
 def test_tap(self):
  node=field(1,b'x')+field(2,b'hidden')+field(3,b'node')+field(4,b'Identity')
  g=field(1,node)+field(12,field(1,b'original'))
  m=field(1,9)+field(7,g)+field(8,b'unchanged')
  z=add_taps(m,['hidden']);gg,s,e=graph(z)
  self.assertEqual(gg[:len(g)],g);self.assertEqual(output_names(gg),['original','hidden']);self.assertEqual(z[e:],field(8,b'unchanged'))
 def test_invalid(self):
  g=field(1,field(2,b'hidden'))+field(12,field(1,b'original'));m=field(7,g)
  for n in ([],['unknown'],['hidden','hidden'],['original']):
   with self.assertRaises(ValueError):add_taps(m,n)
  with self.assertRaises(ValueError):list(fields(b'\x0a\x08\x00'))
if __name__=='__main__':unittest.main()
