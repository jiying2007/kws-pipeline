import torch,unittest
from fusion import bands,mix
class Tests(unittest.TestCase):
 def test_actual_widths(self):
  self.assertEqual(bands([512,512,768,1024,768,512]),((5,0,512),(4,512,768),(3,768,1024)))
 def test_last_largest(self):self.assertEqual(bands([3,4,5]),((2,0,5),))
 def test_eight_masks(self):
  c=torch.arange(12).reshape(2,1,6);n=-c-1;r=bands([6,4,2])
  for m in range(8):
   z=mix(c,n,r,m)
   for i,(_,lo,hi) in enumerate(r):self.assertTrue(torch.equal(z[...,lo:hi],(c if m&(1<<i)else n)[...,lo:hi]))
  self.assertTrue(torch.equal(mix(c,n,r,0),n));self.assertTrue(torch.equal(mix(c,n,r,7),c))
 def test_reject_bad(self):
  c=torch.ones(2,1,6)
  for args in ((c,c[:1],bands([6,4,2]),0),(c,c,bands([6,4,2]),8),(c,c,((1,0,2),(0,3,6)),0),(c,c,((1,0,5),),0)):
   with self.assertRaises(ValueError):mix(*args)
  for w in ([],[0,1],[1,2.5]):
   with self.assertRaises(ValueError):bands(w)
if __name__=='__main__':unittest.main()
