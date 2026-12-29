import unittest
from event_policy import emit_events,associate
class EventPolicyTests(unittest.TestCase):
 def test_scheduler_and_lanes(self):
  w=[dict(cut=10000,lo=0,latency_ms=100,score=[.8,.7]),dict(cut=11000,lo=0,latency_ms=100,score=[.1,.9])]
  raw=emit_events(w,.5,competition=False,cooldown=10000);self.assertEqual([x['lane']for x in raw['emissions']],[0,1]);self.assertEqual(raw['emissions'][0]['available'],11600);self.assertEqual(len(raw['suppressed']),1)
  pair=emit_events(w,.5,competition=True,cooldown=0);self.assertEqual([x['lane']for x in pair['emissions']],[0,1]);self.assertEqual(pair['emissions'][1]['available'],13200);self.assertEqual(pair['suppressed'][0]['reason'],'competition')
 def test_reassigns_flexible_window_to_preserve_both_matches(self):
  events = [dict(lane=0, start=0, end=100), dict(lane=0, start=110, end=210)]
  emissions = [
   dict(lane=0, lo=0, cut=200, available=210),
   dict(lane=0, lo=120, cut=230, available=230),
  ]
  result = associate(events, emissions)
  self.assertEqual(result["matched_events"], [0, 1])
  self.assertEqual(result["delays_samples"], [110, 20])
  self.assertEqual(result["counts"], dict(ambiguous=1, matched=2, miss=0, events=2, emissions=2))
 def test_rejects_nonfinite_policy(self):
  for value in (float("nan"), float("inf"), float("-inf")):
   with self.assertRaises(ValueError):
    emit_events([], value)
   with self.assertRaises(ValueError):
    emit_events([], 0.5, cooldown=value)
   with self.assertRaises(ValueError):
    associate([], [], deadline_samples=value)
 def test_association(self):
  q=[dict(lane=0,start=0,end=1000),dict(lane=0,start=5000,end=6000),dict(lane=1,start=7000,end=8000)]
  w=[dict(lane=0,available=1100,lo=0,cut=1000),dict(lane=0,available=2100,lo=0,cut=2000),dict(lane=0,available=6100,lo=4000,cut=6000),dict(lane=1,available=8100,lo=7000,cut=8000)]
  a=associate(q,w,deadline_samples=2000);self.assertEqual(a['counts']['matched'],3);self.assertEqual(a['counts']['duplicate'],1);self.assertEqual(a['counts']['miss'],0)
if __name__=='__main__':unittest.main()
