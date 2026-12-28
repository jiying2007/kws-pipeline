import unittest
from phone_alignment import align
class TestPhoneAlignment(unittest.TestCase):
    def test_operations(self):
        err,ops=align([1,2,3,4],[1,5,3,4,6]);self.assertEqual(err,2);self.assertEqual([v[2]for v in ops],['match','sub','match','match','ins'])
    def test_deletion_and_empty(self):
        self.assertEqual(align([1,2],[]),(2,[(1,None,'del'),(2,None,'del')]));self.assertEqual(align([],[]),(0,[]))
if __name__=='__main__':unittest.main()
