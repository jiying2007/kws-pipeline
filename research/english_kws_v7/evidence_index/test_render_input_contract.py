import unittest
import numpy as np
from render_input_contract import prepare_tokens,exact_token_intervention,receipt

class RenderInputContractTests(unittest.TestCase):
    def setUp(self):
        self.v={'a':4,'b':5,'c':6}
        self.s=np.arange(768,dtype=np.float32).reshape(3,256)
    def test_single_token_and_row(self):
        a=prepare_tokens('ab',self.v,self.s)
        b=prepare_tokens('ac',self.v,self.s)
        self.assertEqual(a[0].tolist(),[[0,4,5,0]])
        self.assertEqual(a[2],1)
        self.assertTrue(exact_token_intervention(a,b))
        self.assertNotEqual(receipt(*a)['input_sha256'],receipt(*b)['input_sha256'])
        self.assertEqual(receipt(*a)['style_sha256'],receipt(*b)['style_sha256'])
    def test_reject_confounds(self):
        a=prepare_tokens('ab',self.v,self.s)
        self.assertFalse(exact_token_intervention(a,prepare_tokens('abc',self.v,self.s)))
        self.assertFalse(exact_token_intervention(a,prepare_tokens('ca',self.v,self.s)))
        self.assertFalse(exact_token_intervention(a,prepare_tokens('ac',self.v,self.s+1)))
        self.assertFalse(exact_token_intervention(a,a))
    def test_invalid_inputs(self):
        for x in ('','ax','aaaa'):
            with self.assertRaises(ValueError):prepare_tokens(x,self.v,self.s)
        with self.assertRaises(ValueError):prepare_tokens('ab',self.v,self.s.astype(float))
        s=self.s.copy();s[1,0]=np.nan
        with self.assertRaises(ValueError):prepare_tokens('ab',self.v,s)
        with self.assertRaises(ValueError):prepare_tokens('a',{'a':0},self.s)
if __name__=='__main__':unittest.main()
