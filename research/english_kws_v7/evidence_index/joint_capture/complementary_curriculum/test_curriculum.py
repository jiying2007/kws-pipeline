import unittest
from train import pairlist,edit
from summarize import stat
class Curriculum(unittest.TestCase):
 def test_pair(self):
  a=[dict(pair=1,condition='clean',role=0),dict(pair=1,condition='clean',role=1)]
  self.assertEqual(len(pairlist(a)),1)
  with self.assertRaises(ValueError):pairlist(a[:-1])
 def test_edit(self):
  self.assertEqual(edit([1,3,2],[1,2]),1)
 def test_summary(self):
  x=[dict(pair=0,condition='clean',role=i,unique=i==0,foil=i,foreign=i,exact=False,edits=1,ref=3,relative=True,onset_present=True,tail_present=False)for i in (0,1)]
  a=stat(x);self.assertEqual((a['unique'],a['pair_unique'],a['foreign_events'],a['pair_relative']),(1,0,1,1))
  self.assertRaises(ValueError,stat,x[:-1])
if __name__=='__main__':unittest.main()
