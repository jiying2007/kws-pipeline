import unittest
from analyze import analyze
ARMS=('critical_repair','control_repair','word_repair','critical_damage','control_damage','word_damage')
class Test(unittest.TestCase):
 def row(self,d):
  return dict(i=0,base=[[0,0,0],[0,0,0]],sites={'6':{'scores':{a:d for a in ARMS}}})
 def test_nonrise(self):
  o=analyze([self.row([1,0,-1]),self.row([1,2,0])])['6']['critical_repair']
  self.assertEqual(o['true_gain_and_both_negative_nonrise'],1)
  self.assertEqual(o['max_delta'],[1,2,0])
  self.assertEqual(o['true_improved'],2)
 def test_bad(self):
  for x in ([],[self.row([1,2])],[self.row([1,2,float('nan')])]):
   with self.assertRaises(ValueError):analyze(x)
 def test_baseline_view(self):
  r=self.row([1,0,-1]);r['base'][1]=[2,0,0]
  o=analyze([r])['6']
  self.assertEqual(o['critical_repair']['true_improved'],0)
  self.assertEqual(o['critical_damage']['true_improved'],1)
if __name__=='__main__':unittest.main()
