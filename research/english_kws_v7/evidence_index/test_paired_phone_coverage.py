import unittest
from paired_phone_coverage import voice_pairs,match_pair_controls
class T(unittest.TestCase):
 def pair(self,w,s,frames=12,n=2):
  return [dict(word=w,lab=['A']*n,voice=v,sha=str(s+i)*64,frames=frames) for i,v in enumerate(('F','M'))]
 def test_pair(self):
  a=self.pair('new',1);b=self.pair('old',3)
  self.assertEqual(voice_pairs(a),[tuple(a)])
  self.assertEqual(match_pair_controls([a],[b]),[b])
  with self.assertRaises(ValueError):voice_pairs(a[:1])
  with self.assertRaises(ValueError):match_pair_controls([a],[self.pair('bad',5,n=3)])
 def test_reuse(self):
  a=self.pair('a',1);b=self.pair('b',3);c=self.pair('c',5,frames=13);d=self.pair('d',7)
  r=match_pair_controls([a,b],[c,d]);self.assertEqual([q[0]['word'] for q in r],['d','c'])
if __name__=='__main__':unittest.main()
