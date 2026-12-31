import unittest
from role_metrics import paired_metrics
class T(unittest.TestCase):
 def test_role_bias(self):
  q=[dict(family=1,source='x',carrier=0,role=i,relative=1 if i==0 else -1,absolute_top1=i==0)for i in (0,1)]
  r=paired_metrics(q);self.assertEqual(r['absolute'],1);self.assertEqual(r['complete_absolute_pairs'],0);self.assertEqual(r['role']['1']['absolute'],0)
 def test_ties(self):
  q=[dict(family=1,source='x',carrier=0,role=i,relative=0,absolute_top1=True)for i in (0,1)]
  self.assertEqual(paired_metrics(q)['complete_relative_pairs'],0)
 def test_incomplete(self):
  q=[dict(family=1,source='x',carrier=0,role=0,relative=1,absolute_top1=True)]
  with self.assertRaises(ValueError):paired_metrics(q)
  with self.assertRaises(ValueError):paired_metrics(q+q)
if __name__=='__main__':unittest.main()
