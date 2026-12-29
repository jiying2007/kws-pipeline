import unittest,numpy as np
from phonological_map import prototypes,conditional_attributes,NAMES
class PhonologicalMapTests(unittest.TestCase):
 def setUp(self):
  self.ids={p:i+1 for i,p in enumerate('AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split())}
  self.table=prototypes(self.ids)
 def test_v_b_f_distinction(self):
  q=self.table;v=q[self.ids['V']-1];b=q[self.ids['B']-1];f=q[self.ids['F']-1]
  self.assertEqual(v[NAMES.index('voiced')],1);self.assertEqual(f[NAMES.index('voiced')],0);self.assertEqual(v[NAMES.index('fricative')],1);self.assertEqual(b[NAMES.index('fricative')],0)
 def test_conditional_no_fake_blank(self):
  x=np.zeros((3,43),np.float32);x[0,0]=1;x[1,0]=.5;x[1,self.ids['V']]=.25;x[1,self.ids['F']]=.25;x[2,42]=1
  k,a=conditional_attributes(x,self.table);np.testing.assert_array_equal(k,[0,.5,0]);np.testing.assert_array_equal(a[[0,2]],0);self.assertEqual(a[1,NAMES.index('voiced')],.5)
 def test_invalid_input(self):
  x=np.zeros((2,43));x[:,0]=.5
  with self.assertRaises(ValueError):conditional_attributes(x,self.table)
  with self.assertRaises(ValueError):prototypes({'V':1})
if __name__=='__main__':unittest.main()
