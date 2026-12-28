import unittest
from native_timing_receipt import validate_native_timing
class NativeTimingReceiptTests(unittest.TestCase):
    def setUp(self):self.inv=['<bos>','x','<sp>','y','<eos>']
    def test_zero_separator(self):
        r=validate_native_timing(self.inv,[0,1,2,3,4],[0,1,0,0,0],[0,2,0,3,1],self.inv,256,1536)
        self.assertEqual(r[2],('<sp>',512,512));self.assertEqual(r[-1],('<eos>',1280,1536))
    def test_inventory_mismatch(self):
        with self.assertRaises(ValueError):validate_native_timing(self.inv,[0,1,3,2,4],[0]*5,[1]*5,self.inv,256,1280)
    def test_extent_mismatch(self):
        with self.assertRaises(ValueError):validate_native_timing(self.inv,list(range(5)),[0]*5,[1]*5,self.inv,256,1281)
    def test_integer_contract(self):
        with self.assertRaises(ValueError):validate_native_timing(self.inv,list(range(5)),[0]*5,[1.0]*5,self.inv,256,1280)
if __name__=='__main__':unittest.main()
