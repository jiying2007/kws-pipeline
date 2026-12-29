import unittest,math
from endpoint_contract import endpoint_envelope,match_envelope,nested_penalty
class EndpointContractTests(unittest.TestCase):
 def test_clock_envelope(self):self.assertEqual(endpoint_envelope(10,12,(0,1280),(0,400),100), (3300,4580))
 def test_full_interval(self):
  self.assertEqual(match_envelope([0],1600,3000),(False,True))
  self.assertEqual(match_envelope([1500],1600,3000),(True,True))
  self.assertEqual(match_envelope([16000],1600,3000),(False,False))
 def test_penalty(self):
  self.assertEqual(nested_penalty(.4,.8,0),.4);self.assertAlmostEqual(nested_penalty(.4,.8,.5),.4*math.sqrt(.5));self.assertAlmostEqual(nested_penalty(.4,.8,1),.2)
  self.assertEqual(nested_penalty(0,0,1),0.)
 def test_fail_closed(self):
  for a,b in ((.9,.1),(float('nan'),.2),(-.1,.2)):
   with self.assertRaises(ValueError):nested_penalty(a,b,1)
  with self.assertRaises(ValueError):endpoint_envelope(1.5,2,(0,1),(0,1),0)
  with self.assertRaises(ValueError):match_envelope([1],20,10)
