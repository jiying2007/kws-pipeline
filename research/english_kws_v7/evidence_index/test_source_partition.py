import unittest
from source_partition import partition_summary,length_slot_counts,balanced_source_slots
class T(unittest.TestCase):
 def setUp(self):
  self.a=dict(role='train',word='apple',lab=['A','P'],sha='1'*64,voice='1')
  self.b=dict(role='held',word='berry',lab=['B','E','R'],sha='2'*64,voice='2')
 def test_good(self):
  self.assertEqual(partition_summary([self.a,self.b])['held']['words'],1)
  self.assertEqual(length_slot_counts([[['A'],['B','C']],[['D']]]),{1:2,2:1})
 def test_overlap(self):
  for k,v in [('word','apple'),('word','applet'),('lab',['A','P']),('sha','1'*64),('voice','1')]:
   with self.assertRaises(ValueError):partition_summary([self.a,dict(self.b,**{k:v})])
  self.assertEqual(partition_summary([self.a,dict(self.b,voice='1')],speaker_disjoint=False)['held']['rows'],1)
 def test_empty(self):
  with self.assertRaises(ValueError):partition_summary([self.a])
  with self.assertRaises(ValueError):length_slot_counts([[]])
 def test_balanced_cursor(self):
  p={'a':{1:['a1','a2','a3'],2:['a4']},'b':{1:['b1','b2','b3'],2:['b4']}}
  x=balanced_source_slots(p,[1,2],6,('a','b'))
  self.assertEqual({v for b in x for v in b},{v for d in p.values() for a in d.values() for v in a})
  self.assertEqual(x[0],['a1','b4'])
  with self.assertRaises(ValueError):balanced_source_slots(p,[1,2],2,('a','b'))
if __name__=='__main__':unittest.main()
