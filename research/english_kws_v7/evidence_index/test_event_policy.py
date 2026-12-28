import unittest
from event_policy import emit_events,associate
class EventPolicyTests(unittest.TestCase):
 def test_scheduler_and_lanes(self):
  w=[dict(cut=10000,lo=0,latency_ms=100,score=[.8,.7]),dict(cut=11000,lo=0,latency_ms=100,score=[.1,.9])]
  raw=emit_events(w,.5,competition=False,cooldown=10000);self.assertEqual([x['lane']for x in raw['emissions']],[0,1]);self.assertEqual(raw['emissions'][0]['available'],11600);self.assertEqual(len(raw['suppressed']),1)
  pair=emit_events(w,.5,competition=True,cooldown=0);self.assertEqual([x['lane']for x in pair['emissions']],[0,1]);self.assertEqual(pair['emissions'][1]['available'],13200);self.assertEqual(pair['suppressed'][0]['reason'],'competition')
 def test_association(self):
  q=[dict(lane=0,start=0,end=1000),dict(lane=0,start=5000,end=6000),dict(lane=1,start=7000,end=8000)]
  w=[dict(lane=0,available=1100,lo=0,cut=1000),dict(lane=0,available=2100,lo=0,cut=2000),dict(lane=0,available=6100,lo=4000,cut=6000),dict(lane=1,available=8100,lo=7000,cut=8000)]
  a=associate(q,w,deadline_samples=2000);self.assertEqual(a['counts']['matched'],3);self.assertEqual(a['counts']['duplicate'],1);self.assertEqual(a['counts']['miss'],0)
if __name__=='__main__':unittest.main()
