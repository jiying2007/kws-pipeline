import unittest
from manifest_coverage import coverage
def row(s,parts,i,root='r',voice='v'):
 return dict(split=s,parts=parts,body_index=i,root=root,source=root+'-'+voice)
class Tests(unittest.TestCase):
 def test_path(self):
  r=[row('train',[['AE','B'],['R','AA','K'],['S','T']],1),row('held',[['AA'],['B','R','AA'],['K']],1,voice='v2')]
  x=coverage(r);self.assertEqual(x['transfer']['held_full_body_in_train_sentences'],1)
  self.assertEqual(x['transfer']['shared_roots'],1);self.assertEqual(x['transfer']['shared_sources'],0)
  self.assertEqual(x['train']['position']['initial'],['R'])
 def test_unsupported(self):
  with self.assertRaises(ValueError):coverage([row('train',[['AE','BOGUS']],0)])
if __name__=='__main__':unittest.main()
