"""Known failure contract for research baseline; passing does not imply repaired."""
import unittest
from adaptive_energy_endpoint import AdaptiveEndpoint
class ExistingFailure(unittest.TestCase):
 def events(self,seq):
  d=AdaptiveEndpoint()
  return [v[1]//16 for x in seq if (v:=d.step(x)) is not None]
 def test_level_step(self):
  self.assertEqual(self.events([-60]*100+[-45]*600),[5600,9200,12800])
 def test_embedded_speech_invisible(self):
  self.assertEqual(self.events([-60]*100+[-45]*300+[-27]*20+[-45]*280),[5600,9200,12800])
 def test_steady_noise(self):
  self.assertEqual(self.events([-45]*400+[-27]*20+[-45]*280),[8600])
 def test_cold(self):
  self.assertEqual(self.events([-60]*4+[-35]*21+[-60]*20),[])
  self.assertEqual(self.events([-60]*100+[-35]*21+[-60]*20),[2620])
if __name__=='__main__':unittest.main()
