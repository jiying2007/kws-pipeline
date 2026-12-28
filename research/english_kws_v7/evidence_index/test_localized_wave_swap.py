import unittest,numpy as np
from localized_wave_swap import swap_region,adjacent_control,localization_energy
class TestLocalizedWaveSwap(unittest.TestCase):
 def test_strict_locality(self):
  a=np.arange(100,dtype=np.int16);b=-a;c=swap_region(a,b,20,40,4)
  np.testing.assert_array_equal(c[:20],a[:20]);np.testing.assert_array_equal(c[40:],a[40:]);np.testing.assert_array_equal(c[24:36],b[24:36]);self.assertEqual(c[20],a[20]);self.assertEqual(c[39],a[39])
  self.assertEqual(localization_energy(a,c,20,40)['fraction'],1)
 def test_control_and_validation(self):
  self.assertEqual(adjacent_control(20,40,100),(40,60));self.assertEqual(adjacent_control(50,70,100),(30,50))
  self.assertRaises(ValueError,adjacent_control,10,90,100);self.assertRaises(ValueError,swap_region,np.zeros(4),np.zeros(4),0,2,1)
  self.assertRaises(ValueError,swap_region,np.zeros(4,np.int16),np.zeros(4,np.int16),0,2,2)
