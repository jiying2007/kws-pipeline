import unittest
from stream_accounting import summarize_callbacks,consolidate_mothers
class TestStream(unittest.TestCase):
 def test_simultaneous_not_independent(self):
  self.assertEqual(summarize_callbacks({'a':[10,20],'b':[10]},100),dict(samples=100,query_callbacks=3,unique_callback_clocks=2,affected_queries=2,simultaneous_clocks=1))
 def test_same_time_distinct_mothers(self):
  self.assertEqual(consolidate_mothers([('a',{'q':[10]},100),('b',{'q':[10]},100)])['unique_callback_clocks'],2)
 def test_duplicate_mother(self):
  with self.assertRaises(ValueError):consolidate_mothers([('a',{},100),('a',{},100)])
 def test_invalid_clock(self):
  for clocks in ([101],[10,10],[-1],[3,2]):
   with self.assertRaises(ValueError):summarize_callbacks({'q':clocks},100)
 def test_zero_events(self):
  self.assertEqual(consolidate_mothers([('a',{'q':[]},100)])['query_callbacks'],0)
if __name__=='__main__':unittest.main()
