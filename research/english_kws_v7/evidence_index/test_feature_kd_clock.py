import unittest
from feature_kd_clock import *
class ClockTests(unittest.TestCase):
    def test_first(self):
        self.assertEqual(delay_ticks(),7)
        self.assertEqual(STUDENT.at(6),2480)
        self.assertEqual(TEACHER.count(2480),0)
        self.assertEqual(TEACHER.at(0),2520)
        self.assertEqual(STUDENT.at(7),2800)
        self.assertEqual(aligned_count(2799,1,8),0)
        self.assertEqual(aligned_count(2800,1,8),1)
    def test_all_ticks(self):
        for k in range(1000):
            d=delay_ticks()
            self.assertLess(STUDENT.at(k+d-1),TEACHER.at(k))
            self.assertGreaterEqual(STUDENT.at(k+d),TEACHER.at(k))
            self.assertEqual(STUDENT.at(k+d)-TEACHER.at(k),280)
            self.assertEqual(aligned_count(STUDENT.at(k+d),k+2,k+d+2),k+1)
    def test_actual_rows(self):
        self.assertEqual(aligned_count(99999,3,100),3)
        self.assertEqual(aligned_count(99999,100,8),1)
        self.assertEqual(aligned_count(0,1,1),0)
        with self.assertRaises(ValueError):aligned_count(-1,1,1)
        with self.assertRaises(ValueError):delay_ticks(Clock(1,2),Clock(1,3))
if __name__=='__main__':unittest.main()
