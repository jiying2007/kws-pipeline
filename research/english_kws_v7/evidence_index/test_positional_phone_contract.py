import copy,tempfile,unittest,wave
from pathlib import Path
from positional_phone_contract import compile_positions,check_render_receipt,compare_intent
class PositionalPhoneContractTests(unittest.TestCase):
 def setUp(self):
  self.r={'ˈ':156,'ʌ':138,'ə':83,'m':55,'n':56,'A':24};self.o={'ʌ':11,'ə':24,'m':6,'n':25,'e':26,'ɪ':16}
  self.p=[dict(position=[0,0,0],ipa='m',stress=None,renderer_symbols=['m'],observer_symbols=['m']),dict(position=[0,0,1],ipa='ʌ',stress=1,renderer_symbols=['ˈ','ʌ'],observer_symbols=['ʌ']),dict(position=[0,1,0],ipa='ə',stress=0,renderer_symbols=['ə'],observer_symbols=['ə']),dict(position=[0,1,1],ipa='n',stress=None,renderer_symbols=['n'],observer_symbols=['n'])]
 def c(self,p):return compile_positions(p,self.r,self.o,'renderer_rev','observer_rev')
 def test_spans(self):
  x=self.c(self.p);self.assertEqual(x['renderer_ids'],[55,156,138,83,56]);self.assertEqual(x['observer_ids'],[6,11,24,25]);self.assertEqual(x['positions'][1]['renderer_span'],[1,3])
 def test_wrong_order_and_stress(self):
  for k in ('observer_symbols','renderer_symbols'):
   p=copy.deepcopy(self.p);p[1][k],p[2][k]=p[2][k],p[1][k]
   with self.assertRaises(ValueError):self.c(p)
  p=copy.deepcopy(self.p);p[2]['stress']=1
  with self.assertRaises(ValueError):self.c(p)
 def test_gap_and_one_to_many(self):
  p=copy.deepcopy(self.p);p[2]['position']=[0,3,0]
  with self.assertRaises(ValueError):self.c(p)
  p=[dict(position=[0,0,0],ipa='eɪ',stress=1,renderer_symbols=['ˈ','A'],observer_symbols=['e','ɪ'])];self.assertEqual(self.c(p)['observer_ids'],[26,16])
 def test_receipt(self):
  a=self.c(self.p)
  with tempfile.TemporaryDirectory()as d:
   f=Path(d)/'t.wav'
   with wave.open(str(f),'wb')as x:x.setparams((1,2,24000,4,'NONE','not compressed'));x.writeframes(b'\0'*8)
   self.assertEqual(check_render_receipt(a,a['renderer_ids'],'0'*64,24000,f)['frames'],4)
   with self.assertRaises(ValueError):check_render_receipt(a,a['renderer_ids'],'0'*64,22050,f)
   with self.assertRaises(ValueError):check_render_receipt(a,a['renderer_ids'][::-1],'0'*64,24000,f)
 def test_single_position(self):
  p=copy.deepcopy(self.p);p[2].update(ipa='ʌ',renderer_symbols=['ʌ'],observer_symbols=['ʌ']);self.assertTrue(compare_intent(self.c(self.p),self.c(p),[0,1,0]));p[0].update(ipa='n',renderer_symbols=['n'],observer_symbols=['n'])
  with self.assertRaises(ValueError):compare_intent(self.c(self.p),self.c(p),[0,1,0])
 def test_delimiters_not_phone_symbols(self):
  r=dict(self.r,**{'_':1,'^':2,'$':3});p=[dict(position=[0,0,0],ipa='ʌ',stress=1,renderer_symbols=['^','_','ˈ','ʌ','_','$'],observer_symbols=['ʌ'])];self.assertEqual(compile_positions(p,r,self.o,'r','o')['observer_ids'],[11])
 def test_same_position_stress_not_a_phone_only_contrast(self):
  p=copy.deepcopy(self.p);p[1]['stress']=None;self.assertRaises(ValueError,compare_intent,self.c(self.p),self.c(p),[0,0,1])
