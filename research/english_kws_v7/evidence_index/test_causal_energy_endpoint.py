import unittest
from causal_energy_endpoint import EnergyEndpoint
class Tests(unittest.TestCase):
 def test_no_future(self):
  f=EnergyEndpoint();out=[]
  for x in [-80]*10+[-20]*10+[-80]*9:out.append(f.step(x))
  self.assertFalse(any(v is not None for v in out));r=f.step(-80);self.assertEqual(r,(1280,9600,6400,'silence'))
 def test_rearm(self):
  f=EnergyEndpoint();out=[]
  for x in ([-80]*10+[-20]*10+[-80]*12)*2:
   v=f.step(x)
   if v:out.append(v)
  self.assertEqual(len(out),2);self.assertLess(out[0][1],out[1][1])
 def test_reject_short(self):
  f=EnergyEndpoint();self.assertFalse(any(f.step(x) for x in [-80]*10+[-20]*3+[-80]*15))
if __name__=='__main__':unittest.main()
