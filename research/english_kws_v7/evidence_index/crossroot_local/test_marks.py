import unittest,numpy as np
from piper_marks import match,native_marks,targets
class Tests(unittest.TestCase):
 def test_unique(self):
  self.assertEqual(match('kˈɪk',['K','IH1','K']),[(0,1),(2,3),(3,4)])
  self.assertIsNone(match('wɔnt',['W','AA1','N','T']))
  self.assertIsNone(match('kɪks',['K','IH1','K']))
  self.assertIsNotNone(match('ɐɡˈɛn',['AH0','G','EH1','N']))
 def test_native(self):
  inv={c:[i]for i,c in enumerate('^_$kɪˈ .s')};s='kˈɪk s.';ids=[inv['^'][0],inv['_'][0]]
  for c in s:ids.extend([inv[c][0],inv['_'][0]])
  ids+=inv['$'];m,u,q,ws=native_marks([['K','IH1','K'],['Z']],s,ids,[1]*len(ids),inv,160,1)
  self.assertEqual(q,[True,False]);self.assertEqual(len(m),3);self.assertEqual(len(u),1)
  with self.assertRaises(ValueError):native_marks([['K'],['S']],s,ids[:-1],[1]*len(ids),inv,160,1)
 def test_unknown(self):
  y=targets([(0,640,1)],[(640,1280)],15,640)
  self.assertTrue((y.sum(1)==0).any());self.assertTrue((y.sum(1)==1).any())
if __name__=='__main__':unittest.main()
