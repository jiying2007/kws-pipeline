import unittest
from adaptive_energy_endpoint import AdaptiveEndpoint,PriorFragmentEndpoint
class TestAdaptive(unittest.TestCase):
 def test_noise_relative(self):
  d=AdaptiveEndpoint()
  self.assertTrue(all(d.step(-30) is None for _ in range(50)))
  self.assertTrue(all(d.step(-12) is None for _ in range(15)))
  self.assertTrue(all(d.step(-30) is None for _ in range(9)))
  self.assertEqual(d.step(-30),(44*320,75*320,65*320,'silence'))
 def test_short(self):
  d=AdaptiveEndpoint(hang_blocks=3)
  for x in [-45]*25+[-20]*10+[-45]*2:self.assertIsNone(d.step(x))
  self.assertEqual(d.step(-45),(19*320,38*320,35*320,'silence'))
 def test_prefix_and_bounded(self):
  prefix=[-40]*30+[-15]*20+[-40]*12
  a,b=AdaptiveEndpoint(),AdaptiveEndpoint()
  self.assertEqual([a.step(x) for x in prefix],[b.step(x) for x in prefix])
  for x in [-40]*200:b.step(x)
  self.assertEqual(len(b.history),100)
 def test_nan(self):
  with self.assertRaises(ValueError):AdaptiveEndpoint().step(float('nan'))
 def test_invalid(self):
  with self.assertRaises(ValueError):AdaptiveEndpoint(high_margin=3)
 def test_prior_fragment(self):
  d=PriorFragmentEndpoint(hang_blocks=3)
  vals=[-40]*30+[-15]*12+[-40]*3+[-15]*12+[-40]*3
  segs=[v for x in vals if (v:=d.step(x)) is not None]
  self.assertEqual(len(segs),2)
  self.assertEqual(segs[1][0],segs[0][0])
  self.assertEqual(segs[1][3],'union')
  self.assertGreater(segs[1][1],segs[0][1])
if __name__=='__main__':unittest.main()
