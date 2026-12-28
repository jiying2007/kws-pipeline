import unittest
from candidate_ceiling import event_ceiling
from cascade_budget import RisingGate,SampleBudget,service_queue
class CandidateCeilingTests(unittest.TestCase):
 def test_exclusive_misses(self):
  row=lambda f,v,legal,cut=1000:dict(flow=f,query_legal=legal,verified=v,lo=0,start=100,end=1100,cut=cut)
  rows=[row('a',True,False),row('b',False,True),row('c',True,True),row('d',True,True),row('d',False,True,2000),row('x',True,True)]
  self.assertEqual(event_ceiling('abcd',rows,[0,0,100,0,0,0],sample_rate=1000,tail_samples=0),dict(total=4,legal=3,teacher_pass=2,teacher_service_ontime=2,miss_gate=1,miss_teacher=1,miss_service=0))
  self.assertEqual(event_ceiling('abcd',rows,[0,0,101,0,0,0],sample_rate=1000,tail_samples=0)['miss_service'],1)
 def test_plateau_chunk_not_session(self):
  seq=[.10,1.20,1.21,1.22,.10,1.20];a=RisingGate(1,2);b=RisingGate(1,2)
  self.assertEqual([i for i,v in enumerate(seq)if any(a.step('same',[v]))],[1,5])
  self.assertEqual([i for i,v in enumerate(seq)if any(b.step(i//3,[v]))],[1,3,5])
 def test_serial_queue(self):
  self.assertEqual(service_queue([1,21,41],[112,112,112],sample_rate=1000),[112,204,296])
if __name__=='__main__':unittest.main()
