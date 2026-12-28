import math
import unittest
from event_scan_contract import position, strict_calibration_max

class EventScanContractTests(unittest.TestCase):
    def test_half_open_absence_and_deadline(self):
        self.assertEqual(position(0, 10, 10, 30, 5), 'absent')
        self.assertEqual(position(0, 11, 10, 30, 5), 'associated')
        self.assertEqual(position(10, 35, 10, 30, 5), 'associated')
        self.assertEqual(position(10, 36, 10, 30, 5), 'stale')
        self.assertEqual(position(30, 36, 10, 30, 5), 'absent')
    def test_calibration_excludes_late_stale_evidence(self):
        rows=[(True,0,10,10,30,5,.2),(True,10,36,10,30,5,.99),(True,11,35,10,30,5,.95),(False,0,36,10,30,5,.3)]
        self.assertEqual(strict_calibration_max(rows),math.nextafter(.3,math.inf))
    def test_invalid(self):
        for bounds in ((10,10,10,30,5),(0,10,30,10,5),(0,10,10,30,-1),(0.,10,10,30,5)):
            with self.assertRaises(ValueError):position(*bounds)
        with self.assertRaises(ValueError):strict_calibration_max([])
        with self.assertRaises(ValueError):strict_calibration_max([(False,0,10,10,30,5,float('nan'))])
        with self.assertRaises(ValueError):strict_calibration_max([(True,0,11,10,30,5,.5)])
if __name__=='__main__':unittest.main()
