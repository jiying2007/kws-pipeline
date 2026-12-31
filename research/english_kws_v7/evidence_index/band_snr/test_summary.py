import unittest
from summarize import contrasts
class Tests(unittest.TestCase):
 def test_paired_contrasts(self):
  v=[]
  for role in(0,1):
   for c in ('clean','white5','protected_m5','protected0','white_match0'):
    v.append(dict(pair=0,role=role,condition=c,unique=c in ('clean','protected0')if role==0 else c in ('white5','white_match0')))
  r=contrasts(v)
  self.assertEqual(r['white5->protected0']['gained'],1)
  self.assertEqual(r['white5->protected0']['lost'],1)
if __name__=='__main__':unittest.main()
