import unittest
from pairs import build
class Tests(unittest.TestCase):
 def fixtures(self):
  r=dict(group=1,onset=0,condition='clean',physical_release=9000,body_index=1,kind='extension',body_interval=[1000,2000],two_interval=[1000,4000])
  return [dict(r,role=0,words=['say','walk','over'],parts=[['S'],['W','AO','K'],['OW']]),dict(r,role=1,words=['say','walked','over'],parts=[['S'],['W','AO','K','T'],['OW']],body_interval=[1100,2400],two_interval=[1100,4300])]
 def test_pair_shared_window(self):
  _,rr,sp,cand=next(build(self.fixtures()));self.assertEqual(sp['local'],[680,2720]);self.assertEqual(sp['full'],[0,5580]);self.assertEqual(cand['full'][1]['text'],'walked over')
 def test_same_chain(self):
  a,b=self.fixtures();a.update(kind='juncture',words=['say','grey','tie'],parts=[['S'],['G','R','EY'],['T','AY']]);b.update(kind='juncture',words=['say','great','eye'],parts=[['S'],['G','R','EY','T'],['AY']]);_,_,_,c=next(build([a,b]));self.assertEqual(c['full'][0]['phones'],c['full'][1]['phones']);self.assertNotEqual(c['full'][0]['text'],c['full'][1]['text'])
 def test_clip_end(self):
  a,b=self.fixtures();a['physical_release']=b['physical_release']=4500;_,_,s,_=next(build([a,b]));self.assertEqual(s['full'][1],4500)
if __name__=='__main__':unittest.main()
