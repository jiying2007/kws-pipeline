import unittest
from gate import *
def row(kind,score,q='a',expected='a',loc=True):
 return dict(kind=kind,query=expected,body_interval=[2560,5120],top={'suffix':{q:dict(score=score,window=[2,4]if loc else[7,9])}},greedy=[])
class Test(unittest.TestCase):
 def test_suffix_reject(self):
  self.assertEqual(event(row('suffix',5),'suffix',0),'false_suffix')
  self.assertEqual(event(row('unrelated',5),'suffix',6),'reject_unrelated')
 def test_wrong_loc(self):
  self.assertEqual(event(row('pos',3,'b'),'suffix',2),'wrong')
  self.assertEqual(event(row('pos',3,loc=False),'suffix',2),'mislocated')
 def test_freeze(self):
  r=[row('pos',5),row('suffix',3),row('unrelated',1)]
  best,_=fit(r,'suffix');self.assertEqual(best['threshold'],4);self.assertEqual(best['hit'],1)
 def test_disabled(self):
  best,_=fit([row('pos',3),row('suffix',5)],'suffix');self.assertIsNone(best['threshold'])
if __name__=='__main__':unittest.main()
