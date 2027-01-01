import unittest
from gate import located,event,counts,fit

def r(kind,body,score,loc=True):
 return dict(kind=kind,body=body,body_interval=[2560,5120],top={'competition':{'a':{'score':score,'window':[2,4]if loc else[7,9]},'b':{'score':score-1,'window':[2,4]}}},greedy=[])
class Tests(unittest.TestCase):
 def test_loc(self):
  self.assertTrue(located([2,4],[2560,5120]));self.assertFalse(located([6,8],[2560,5120]))
 def test_negative_and_wrong(self):
  self.assertEqual(event(r('negative','z',3),'competition',2),'false');self.assertEqual(event(r('pos','b',3),'competition',2),'wrong');self.assertEqual(event(r('pos','a',3,False),'competition',2),'mislocated')
 def test_reject_threshold(self):
  v=[r('pos','a',5),r('negative','z',3)]
  best,_=fit(v,'competition');self.assertEqual(best['threshold'],4);self.assertEqual(best['hit'],1);self.assertEqual(best['false'],0)
 def test_disabled_when_unseparable(self):
  best,_=fit([r('pos','a',3),r('negative','z',5)],'competition');self.assertIsNone(best['threshold']);self.assertEqual(best['hit'],0)
if __name__=='__main__':unittest.main()
