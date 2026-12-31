import unittest
from train import edit
from summarize import stat
class ReadoutTest(unittest.TestCase):
 def test_edit(self):
  self.assertEqual(edit([1,2,4],[1,3,4]),1)
  self.assertEqual(edit([],[1,2]),2)
  self.assertEqual(edit([1,2],[]),2)
 def test_pairs(self):
  def r(p,role,unique):return dict(pair=p,condition='clean',role=role,unique=unique,body=int(unique),foil=0,exact=unique,edits=int(not unique),ref=3,relative=True)
  x=[r(1,0,True),r(1,1,True),r(2,0,True),r(2,1,False)]
  self.assertEqual(stat(x)['pair_unique'],1)
  self.assertEqual(stat(x)['pair_relative'],2)
  self.assertRaises(ValueError,stat,x[:-1])
if __name__=='__main__':unittest.main()
